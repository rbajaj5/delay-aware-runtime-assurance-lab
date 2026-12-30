package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
)

type checkedTree struct {
	Status            string
	Passed            int
	Problems, Skipped []string
}
type testBatch struct {
	Project string
	Tips    [3]string
	Pairs   [3]string
	Joint   string
	Nodes   [7]checkedTree // A B C AB AC BC ABC
}

// Replay the first four eligible pair-clean triples per project. Never
// filter on toolchain compatibility, tests, or the full group result.
func (h history) testGroups(c cohort, rows []trial, out string, compat *history) {
	cache := map[string]checkedTree{}
	var report []testBatch
	for _, r := range rows {
		if r.Joint == nil {
			continue
		}
		x := testBatch{Project: c.Source.Project, Tips: r.Tips}
		for j := range edges {
			x.Pairs[j] = r.Pairs[j].Tree
		}
		x.Joint = r.Joint[0].Tree
		refs := []string{x.Tips[0], x.Tips[1], x.Tips[2], x.Pairs[0], x.Pairs[1], x.Pairs[2], x.Joint}
		for start := 0; start < len(refs); start += 3 {
			var wg sync.WaitGroup
			end := min(start+3, len(refs))
			for j := start; j < end; j++ {
				if refs[j] == "" {
					x.Nodes[j].Status = "conflict"
					continue
				}
				if prev, ok := cache[refs[j]]; ok {
					x.Nodes[j] = prev
					continue
				}
				wg.Add(1)
				go func() {
					defer wg.Done()
					view := h
					if j == 6 {
						view = history{filepath.Join(h.dir, "lane0"), h.mirror + string(os.PathListSeparator) + filepath.Join(h.dir, "objects")}
					}
					var v testResult
					if compat == nil {
						v = view.inspect(c.Source.Project, refs[j], true).Checks
					} else {
						work, err := os.MkdirTemp("", "tritest-")
						must(err)
						defer os.RemoveAll(work)
						view.extract(refs[j], work, nil, func(string) bool { return true })
						extra := ""
						if c.Source.Project == "gorilla/mux" {
							dep := filepath.Join(work, "ctx")
							must(os.Mkdir(dep, 0700))
							compat.extract(contextPin.Tip, dep, nil, func(n string) bool { return n == "context.go" || n == "doc.go" })
							must(os.WriteFile(filepath.Join(dep, "go.mod"), []byte("module github.com/gorilla/context\n\ngo 1.22\n"), 0600))
							extra = "require github.com/gorilla/context v0.0.0\nreplace github.com/gorilla/context => ./ctx\n"
						}
						v = testPackage(work, c.Source.Project, extra, true)
					}
					x.Nodes[j] = checkedTree{v.Status, len(v.Tests), v.Problems, v.Skipped}
				}()
			}
			wg.Wait()
			for j := start; j < end; j++ {
				cache[refs[j]] = x.Nodes[j]
			}
		}
		report = append(report, x)
		writeJSON(filepath.Join(out, filepath.Base(c.Source.Project)+"-tests.json"), report)
		fmt.Print(c.Source.Project, " ", len(report))
		for _, n := range x.Nodes {
			fmt.Print(" ", n.Status)
		}
		fmt.Println()
		if len(report) == 4 {
			break
		}
	}
}
