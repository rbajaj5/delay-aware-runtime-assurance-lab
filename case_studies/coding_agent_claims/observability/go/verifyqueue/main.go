// Command verifyqueue checks the published data without executing any upstream Go code.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

type record struct {
	Tree, Function, Generated, Status string
	Cases, Failures, Skipped          []string
	Observations                      map[string]string
}
type batch struct{ Checks map[string]record }
type original struct {
	Runs struct {
		Groups []struct {
			Group int
			Cells []string
		}
	}
}
type counts struct{ complete, clean, eligible, candidates int }

func require(ok bool, msg string) {
	if !ok {
		panic(msg)
	}
}
func read(name string) []byte {
	b, err := os.ReadFile(name)
	if err != nil {
		panic(err)
	}
	return b
}
func parse(name string, target any) {
	if err := json.Unmarshal(read(name), target); err != nil {
		panic(err)
	}
}

func tally(rows [7]map[string]bool, size int) counts {
	for _, row := range rows {
		if len(row) != size {
			return counts{}
		}
	}
	c := counts{complete: 1, clean: 1}
	for id := range rows[0] {
		pass := true
		for i, row := range rows {
			value, ok := row[id]
			if !ok {
				return counts{}
			}
			if i < 6 && !value {
				pass = false
			}
		}
		if pass {
			c.eligible++
			if !rows[6][id] {
				c.candidates++
			}
		} else {
			c.clean = 0
		}
	}
	return c
}

func checkTags(v record, row map[string]bool) {
	require(len(v.Observations) == 12, "missing HTTP comparison")
	for id, s := range v.Observations {
		fields := strings.Fields(s)
		require(len(fields) == 4, "invalid HTTP observation")
		a, b := fields[0], fields[1]
		plain, e := strconv.Atoi(fields[2])
		compressed, f := strconv.Atoi(fields[3])
		require(e == nil && f == nil && plain > compressed && compressed > 0, "invalid lengths")
		pass, ok := row[id]
		require(ok && a == "\"queue\"" && pass == (a != b), "ETag mismatch: "+id)
	}
}

func main() {
	root := ".."
	if len(os.Args) == 2 {
		root = os.Args[1]
	}
	src := filepath.Join(root, "targeted")
	var raw map[string]json.RawMessage
	parse(filepath.Join(src, "observations.json"), &raw)
	results := counts{}
	total := 0
	for _, plan := range []struct {
		project, tag string
		sizes        []int
	}{
		{"etcd", "etcd", []int{1, 1, 4, 8, 36}},
		{"fiber", "pairtags", []int{96, 96}},
		{"go", "json", []int{5}},
		{"prometheus", "flags", []int{336, 336, 0, 0, 0, 0, 0, 24, 180}},
	} {
		var base original
		parse(filepath.Join(root, "same-function", plan.project+".json"), &base)
		require(len(base.Runs.Groups) == len(plan.sizes), "group list drift")
		for j, g := range base.Runs.Groups {
			total++
			require(g.Group == j+1 && len(g.Cells) == 7, "bad reference")
			if plan.sizes[j] == 0 {
				continue
			}
			name := fmt.Sprintf("%s-%d", plan.project, g.Group)
			tag := plan.tag
			if plan.project == "prometheus" && g.Group >= 8 {
				tag = "storage"
			}
			var b batch
			if err := json.Unmarshal(raw[tag], &b); err != nil {
				panic(err)
			}
			source := bytes.ReplaceAll(read(filepath.Join(src, name+".go.txt")), []byte("\r\n"), []byte("\n"))
			hash := fmt.Sprintf("%x", sha256.Sum256(source))
			var meta struct{ Test string }
			require(json.Unmarshal(raw[name], &meta) == nil && meta.Test == hash, "bad test hash")
			var rows [7]map[string]bool
			for i, key := range g.Cells {
				v, ok := b.Checks[key]
				if !ok {
					continue
				}
				require(v.Tree+" "+v.Function == key && v.Generated == hash, "wrong tree or test")
				if (v.Status != "pass" && v.Status != "failed") || len(v.Skipped) > 0 {
					continue
				}
				require((v.Status == "pass") == (len(v.Failures) == 0), "test exit mismatch")
				rows[i] = map[string]bool{}
				for _, id := range v.Cases {
					rows[i][id] = true
				}
				for _, id := range v.Failures {
					rows[i][id] = false
				}
				require(len(rows[i]) == len(v.Cases)+len(v.Failures), "duplicate test ID")
				if plan.project == "fiber" {
					checkTags(v, rows[i])
				}
			}
			c := tally(rows, plan.sizes[j])
			results.complete += c.complete
			results.clean += c.clean
			results.eligible += c.eligible
			results.candidates += c.candidates
		}
	}
	fmt.Printf("%d groups: %d complete, %d with six green controls, %d incomplete\n", total, results.complete, results.clean, total-results.complete)
	fmt.Printf("%d named cases with six green controls; %d ABC-only failures\n", results.eligible, results.candidates)
}
