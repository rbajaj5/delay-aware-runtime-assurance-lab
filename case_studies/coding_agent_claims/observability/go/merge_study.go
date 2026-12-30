package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
)

// Independently check each writer's changed keys, including deletions.
// An identical proposal can already be satisfied without accepting A's write.
func intentPresent(base, proposal, file settingsFile) bool {
	for k, v := range proposal {
		initial, exists := base[k]
		if exists && initial == v {
			continue
		}
		if now, ok := file[k]; !ok || now != v {
			return false
		}
	}
	for k := range base {
		if _, exists := proposal[k]; !exists {
			if _, stillHere := file[k]; stillHere {
				return false
			}
		}
	}
	return true
}

type mergeCell struct {
	Case    string     `json:"case"`
	Policy  string     `json:"policy"`
	First   string     `json:"first"`
	Count   int        `json:"runs"`
	Example mergeTrace `json:"example"`
}

type mergeReport struct {
	Go        string      `json:"go"`
	Platform  string      `json:"platform"`
	Procs     int         `json:"gomaxprocs"`
	Repeats   int         `json:"repetitions_per_cell"`
	Scenarios []editCase  `json:"scenarios"`
	Cells     []mergeCell `json:"orders"`
}

func mergeStudy(n int) (mergeReport, error) {
	result := mergeReport{runtime.Version(), runtime.GOOS + "/" + runtime.GOARCH, runtime.GOMAXPROCS(0), n, editCases, nil}
	for _, c := range editCases {
		for _, policy := range []string{"fenced", "owner_merge"} {
			auto := policy == "owner_merge"
			byOrder := map[string]*mergeCell{}
			for _, first := range []string{"A", "B"} {
				trace := mergeSession(c, auto, first, false)
				if trace.Events[2].Who != first {
					return result, fmt.Errorf("unexpected forced order")
				}
				byOrder[first] = &mergeCell{c.Name, policy, first, 0, trace}
			}
			for j := 0; j < n; j++ {
				trace := mergeSession(c, auto, "", j%2 == 1)
				cell := byOrder[trace.Events[2].Who]
				if cell == nil || !reflect.DeepEqual(cell.Example, trace) {
					return result, fmt.Errorf("unexpected interleaving %s %s", c.Name, policy)
				}
				if cell.Count == 0 {
					cell.Example = trace
				}
				cell.Count++
			}
			for _, first := range []string{"A", "B"} {
				result.Cells = append(result.Cells, *byOrder[first])
			}
		}
	}
	return result, nil
}

func (r mergeReport) table() [][]string {
	rows := [][]string{strings.Split("case,policy,first,runs,staged,auto_checks,merged,already_applied,pending_review,lost_accepted_edits,both_intents_present,rule_violations", ",")}
	scenarios := map[string]editCase{}
	for _, c := range r.Scenarios {
		scenarios[c.Name] = c
	}
	for _, cell := range r.Cells {
		n, trace, c := cell.Count, cell.Example, scenarios[cell.Case]
		last := trace.Events[len(trace.Events)-1]
		final := last.Stored
		staged, lost, violations, checks := 0, 0, 0, 0
		for _, e := range trace.Events {
			switch e.Kind {
			case "staged":
				staged++
			case "committed":
				lost += indicator(!intentPresent(c.Base, e.Stored, final))
			case "claim":
			default:
				checks++
			}
			if c.Exclusive && e.Stored["FAST"] && e.Stored["SAFE"] {
				violations++
			}
		}
		both := intentPresent(c.Base, c.A, final) && intentPresent(c.Base, c.B, final)
		rows = append(rows, cells(c.Name, cell.Policy, cell.First, n, n*staged, n*checks,
			n*indicator(last.Kind == "merged"), n*indicator(last.Kind == "already_applied"),
			n*indicator(trace.Pending), n*lost, n*indicator(both), n*violations))
	}
	return rows
}

func runMergeStudy(n int, out string) error {
	result, err := mergeStudy(n)
	if err != nil {
		return err
	}
	table := asCSV(result.table())
	if out != "" {
		data, err := json.MarshalIndent(result, "", "  ")
		if err != nil {
			return err
		}
		if err = os.Mkdir(out, 0755); err != nil {
			return fmt.Errorf("use a new output directory: %w", err)
		}
		if err = os.WriteFile(filepath.Join(out, "runs.json"), append(data, '\n'), 0644); err != nil {
			return err
		}
		if err = os.WriteFile(filepath.Join(out, "orders.csv"), table, 0644); err != nil {
			return err
		}
	}
	fmt.Printf("%d publish tests; GOMAXPROCS=%d\n", n*2*len(editCases), result.Procs)
	_, err = os.Stdout.Write(table)
	return err
}
