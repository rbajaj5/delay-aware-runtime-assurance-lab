package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
)

// Independent of go test on the combined branch: use just one branch's test
// sources with another tree's implementation. A test can depend on a private
// symbol. Such failures are counted separately, not assumed runtime defects.
type audit struct {
	Project, Merge, Candidate            string
	StaleOwner, MergedOwner, MergedTopic *testResult
}

func (h history) cross(project, code, suite string) *testResult {
	dir, err := os.MkdirTemp("", "cross-")
	must(err)
	defer os.RemoveAll(dir)
	h.extract(code, dir, nil, func(n string) bool { return !strings.HasSuffix(n, "_test.go") })
	h.extract(suite, dir, nil, func(n string) bool { return strings.HasSuffix(n, "_test.go") })
	checks := runTests(dir, project)
	return &checks
}

func runAudit(root, dir, out, selection string) {
	var samples []sample
	data, err := os.ReadFile(selection)
	must(err)
	must(json.Unmarshal(data, &samples))
	if len(samples) != len(sources) {
		panic("wrong project count")
	}
	var rows []audit
	for i, s := range sources {
		h := openHistory(root, dir, s)
		picked := selectPairs(h, s)
		if !reflect.DeepEqual(picked, samples[i]) {
			panic("unrecognized selection")
		}
		for _, p := range picked.Scanned {
			if p.Skip != "" {
				continue
			}
			tree, _ := h.merge(p)
			a := audit{Project: s.Project, Merge: p.Merge, Candidate: tree}
			var wg sync.WaitGroup
			wg.Add(1)
			go func() { defer wg.Done(); a.StaleOwner = h.cross(s.Project, p.Topic, p.Owner) }()
			if tree != "" {
				wg.Add(2)
				go func() { defer wg.Done(); a.MergedOwner = h.cross(s.Project, tree, p.Owner) }()
				go func() { defer wg.Done(); a.MergedTopic = h.cross(s.Project, tree, p.Topic) }()
			}
			wg.Wait()
			fmt.Println(s.Project, p.Merge[:8], "late topic against owner suite:", a.StaleOwner.Status)
			rows = append(rows, a)
			writeJSON(filepath.Join(out, "audits.json"), rows)
		}
	}
}
