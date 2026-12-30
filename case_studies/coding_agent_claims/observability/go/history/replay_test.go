package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
)

func TestDecisionsIgnoreHistoricalOutcome(t *testing.T) {
	pass := testResult{Status: "pass"}
	r := result{Tree: "proposed", Left: pass, Right: pass, Combined: &pass}
	a := decide(r)
	r.RecordedTree = "different"
	if !reflect.DeepEqual(a, decide(r)) || a["functions"] != "merge" {
		t.Fatal(a)
	}
	r.TopicChanged = []string{"f.go:Parse"}
	if d := decide(r); d["test_union"] != "merge" || d["functions"] != "changed function" {
		t.Fatal(d)
	}
	r.MissingTests = []string{"TestOne"}
	if d := decide(r); d["suite"] != "merge" || d["test_union"] != "missing parent test" {
		t.Fatal(d)
	}
	r.Left.Status = "unavailable"
	if d := decide(r); d["suite"] != "parent not green" {
		t.Fatal(d)
	}
	r.Tree = ""
	r.Combined = nil
	if d := decide(r); d["git"] != "conflict" {
		t.Fatal(d)
	}
}

func TestFunctionAndTestNames(t *testing.T) {
	f := func(src string) map[string]string {
		m := map[string]string{}
		digest("a.go", []byte("package a\n"+src), m)
		return m
	}
	base := f("func A()int{return 1}\nfunc B(){}")
	changed := f("func A()int{return 2}")
	same := f("// note\nfunc A() int { return 2 }")
	if len(lost(base, changed, same)) != 0 || !slices.Equal(lost(base, changed, base), []string{"a.go:A", "a.go:B"}) {
		t.Fatal("mismatch")
	}
	if x := absent([]string{"B", "A"}, []string{"A", "C"}, []string{"B"}); !slices.Equal(x, []string{"A", "C"}) {
		t.Fatal(x)
	}
}

func TestSavedReplay(t *testing.T) {
	var runs []result
	var audits []audit
	var events []delivery
	for name, dst := range map[string]any{"runs": &runs, "audits": &audits, "delivery": &events} {
		b, err := os.ReadFile(filepath.Join("..", "..", "history-results", name+".json"))
		if err != nil {
			t.Fatal(err)
		}
		if err = json.Unmarshal(b, dst); err != nil {
			t.Fatal(err)
		}
	}
	if len(runs) != 25 || len(runs) != len(audits) || len(runs) != len(events) {
		t.Fatal("scope")
	}
	for i, r := range runs {
		a, e := audits[i], events[i]
		if r.Merge != a.Merge || r.Merge != e.Merge || r.Tree != a.Candidate || !reflect.DeepEqual(decide(r), r.Decisions) {
			t.Fatal(r.Merge)
		}
		if r.Tree == "" {
			if len(r.Conflict) == 0 || e.Status != "conflict" || a.MergedOwner != nil || a.MergedTopic != nil {
				t.Fatal(r.Merge)
			}
			continue
		}
		if !slices.Equal(absent(r.Left.Tests, r.Right.Tests, r.Combined.Tests), r.MissingTests) {
			t.Fatal(r.Merge)
		}
		if e.Status == "injected" {
			if e.Next == "" || e.Next == r.Merge || e.Blind != r.Merge || e.Checked != e.Next {
				t.Fatal(r.Merge)
			}
		} else if e.Status != "tip" || r.Merge != sources[0].Tip {
			t.Fatal(r.Merge)
		}
	}
}
