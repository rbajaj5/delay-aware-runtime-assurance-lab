package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func evidenceFile(t *testing.T, name string, dst any) {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("..", "..", "triple-results", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(data, dst); err != nil {
		t.Fatal(err)
	}
}

func TestTriples(t *testing.T) {
	n := 0
	for i, file := range []string{"triples", "expanded"} {
		var groups []cohort
		evidenceFile(t, file, &groups)
		pins := [][]source{triadSources, moreSources}[i]
		if len(groups) != len(pins) {
			t.Fatal("incomplete screen")
		}
		for j, c := range groups {
			if pins[j] != c.Source || c.Eligible != len(c.Groups) {
				t.Fatal(c.Source)
			}
			if len(c.Groups) == 0 {
				continue
			}
			var rows []trial
			evidenceFile(t, filepath.Base(c.Source.Project), &rows)
			if len(rows) != c.Eligible {
				t.Fatal(c.Source)
			}
			for k, v := range rows {
				if v.Tips != c.Groups[k].Tips || v.Joint == nil {
					t.Fatal(k)
				}
				for e, z := range v.Pairs {
					if len(z.Tree) != 40 || len(v.Joint[e].Tree) != 40 || v.Joint[e].Tree != v.Joint[0].Tree {
						t.Fatal(k)
					}
				}
				n++
			}
		}
	}
	if n != 339 {
		t.Fatal(n)
	}
}

func TestRegistrationControl(t *testing.T) {
	var r controlRun
	evidenceFile(t, "control", &r)
	if len(r.States) != 8 || len(r.Queue) != 6 {
		t.Fatal("missing schedule")
	}
	for k, c := range r.States {
		if k == "ABC" {
			if c.Package.Status != "failed" || !slices.Contains(c.Package.Problems, "TestJointRegistration") {
				t.Fatal(c)
			}
		} else if c.Package.Status != "pass" || c.Package.Passed != 221 {
			t.Fatal(k)
		}
	}
	for _, a := range r.Queue {
		pair := []byte(a.Order[:2])
		slices.Sort(pair)
		if a.Guarded != r.States[string(pair)].Tree || a.PairOnly != r.States["ABC"].Tree || a.Pending != a.Order[2:] {
			t.Fatal(a)
		}
	}
}

func TestAdjacentTipsExcluded(t *testing.T) {
	h := history{dir: t.TempDir()}
	h.git("init", "--bare", "-q")
	commit := func(v string, parents ...string) string {
		b, err := h.input(v, "hash-object", "-w", "--stdin")
		must(err)
		tree, err := h.input("100644 blob "+string(b[:40])+"\tlib.go\n", "mktree")
		must(err)
		args := []string{"commit-tree", string(tree[:40]), "-m", v}
		for _, p := range parents {
			args = append(args, "-p", p)
		}
		return h.git(args...)
	}
	base := commit("0")
	a, b, c := commit("a", base), commit("b", base), commit("c", base)
	ab := commit("ab", a, b)
	abc := commit("abc", ab, c)
	groups := h.groups(source{"toy", abc})
	if groups.Eligible != 1 || groups.Groups[0].Tips != [3]string{c, a, b} || groups.Groups[0].Bases != [3]string{base, base, base} {
		t.Fatal(groups)
	}
}
