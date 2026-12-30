package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
)

type boundary struct {
	name        string
	finish, lag int
}

var boundaries = []boundary{{"handoff", expiry, 1}, {"publish", expiry + service, 0}}

type observed struct {
	Test    string `json:"test"`
	Policy  string `json:"policy"`
	First   string `json:"first"`
	Count   int    `json:"count"`
	Example run    `json:"example"`
}
type contentionReport struct {
	Go      string     `json:"go"`
	OS      string     `json:"os"`
	Arch    string     `json:"arch"`
	Procs   int        `json:"gomaxprocs"`
	Repeats int        `json:"repetitions_per_cell"`
	Matched []run      `json:"matched"`
	Orders  []observed `json:"orders"`
}

// Determine the interleaving from the locked destination log, not launch order.
func firstAt(r run, b boundary) string {
	if r.Policy == "proof_only" {
		return "serial"
	}
	for _, e := range r.Trace {
		if e.tick == b.finish && (e.kind == "published" || e.kind == reject || strings.HasPrefix(e.kind, grant)) {
			return e.actor
		}
	}
	return ""
}

func checkTrace(r run, n int) error {
	a, err := inspect(events(n, r.Policy, r.Trace))
	if err != nil {
		return err
	}
	if a.lost != strings.Join(r.Lost, "") || a.review != strings.Join(r.Review, "") ||
		a.stored != strings.Join(r.Final, "") || a.wait != r.Wait || a.blocked != indicator(r.Blocked) {
		return fmt.Errorf("trace audit disagrees with destination: %s case %d", r.Policy, n)
	}
	return nil
}

func study(n int) (contentionReport, error) {
	result := contentionReport{Go: runtime.Version(), OS: runtime.GOOS, Arch: runtime.GOARCH, Procs: runtime.GOMAXPROCS(0), Repeats: n}
	for i, ref := range simulateAll().Runs {
		finish, lag := absent, absent
		if ref.Finish != nil {
			finish = *ref.Finish
		}
		if ref.Response != nil {
			lag = *ref.Response - finish
		}
		got := concurrentSession(ref.Policy, finish, lag, "", false)
		if !reflect.DeepEqual(got, ref) {
			return result, fmt.Errorf("schedule %d %s differs from reference", i/3+1, ref.Policy)
		}
		if err := checkTrace(got, i/3+1); err != nil {
			return result, err
		}
		result.Matched = append(result.Matched, got)
	}
	for i, b := range boundaries {
		for _, policy := range policies {
			orders := []string{"A", "B"}
			if policy == "proof_only" {
				orders = []string{"serial"}
			}
			cells := map[string]*observed{}
			for _, first := range orders {
				r := concurrentSession(policy, b.finish, b.lag, first, false)
				if firstAt(r, b) != first {
					return result, fmt.Errorf("wrong forced order %s", first)
				}
				if err := checkTrace(r, 14+i); err != nil {
					return result, err
				}
				cells[first] = &observed{Test: b.name, Policy: policy, First: first, Example: r}
			}
			for trial := 0; trial < n; trial++ {
				r := concurrentSession(policy, b.finish, b.lag, "", trial%2 == 1)
				cell := cells[firstAt(r, b)]
				if cell == nil || !reflect.DeepEqual(r, cell.Example) {
					return result, fmt.Errorf("unexplained interleaving: %+v", r)
				}
				if cell.Count == 0 {
					cell.Example = r
				}
				cell.Count++
			}
			for _, first := range orders {
				result.Orders = append(result.Orders, *cells[first])
			}
		}
	}
	return result, nil
}

func (r contentionReport) table() [][]string {
	rows := [][]string{strings.Split("test,policy,first,runs,lost_edits,review,both_edits_present,blocked,total_wait_ticks", ",")}
	for _, c := range r.Orders {
		x := c.Example
		both := slices.Contains(x.Final, "A") && slices.Contains(x.Final, "B")
		rows = append(rows, cells(c.Test, c.Policy, c.First, c.Count, c.Count*len(x.Lost), c.Count*len(x.Review),
			c.Count*indicator(both), c.Count*indicator(x.Blocked), c.Count*x.Wait))
	}
	return rows
}

func runConcurrent(n int, out string) error {
	result, err := study(n)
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
	fmt.Printf("%d matched traces; %d boundary runs; GOMAXPROCS=%d\n", len(result.Matched), n*len(policies)*len(boundaries), result.Procs)
	_, err = os.Stdout.Write(table)
	return err
}
