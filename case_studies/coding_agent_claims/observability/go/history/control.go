package main

import (
	"fmt"
	"path/filepath"
	"strings"
	"sync"
)

// Add one isolated integration test and three empty hooks to pflag. The
// hook call order is fixed by the program, not by branch arrival order.
const hookTest = `package pflag

import "testing"

func TestJointRegistration(t *testing.T) {
 defer func(){if err:=recover();err!=nil{t.Fatalf("registration error: %v",err)}}()
 f:=NewFlagSet("lab",ContinueOnError)
 configure(f)
 addDash(f)
 addUnderscore(f)
}
`

var hooks = [3]string{"addDash", "addUnderscore", "configure"}
var bodies = [3]string{
	`f.String("log-level","info","dash spelling")`,
	`f.String("log_level","debug","underscore spelling")`,
	`f.SetNormalizeFunc(func(_ *FlagSet, s string) NormalizedName {
    if s=="log_level" {return "log-level"}
    return NormalizedName(s)
 })`,
}

type cell struct {
	Tree    string
	Package checkedTree
}
type controlRun struct {
	Source source
	States map[string]cell
	Queue  []admission
}
type admission struct{ Order, Pending, PairOnly, Guarded string }

func bit(name, key string) int {
	if strings.Contains(name, key) {
		return 1
	}
	return 0
}

func positive(root, dir, out string) {
	s := triadSources[0]
	h := openHistory(root, dir, s)
	// A private index; no checkout and no changes to the mirror.
	h.git("read-tree", s.Tip)
	add := func(name, src string) {
		raw, err := h.input(src, "hash-object", "-w", "--stdin")
		must(err)
		h.git("update-index", "--add", "--cacheinfo", "100644,"+strings.TrimSpace(string(raw))+","+name)
	}
	hook := func(i int, body string) {
		add(fmt.Sprintf("agent%d_test.go", i), "package pflag\nfunc "+hooks[i]+"(f *FlagSet){"+body+"}\n")
	}
	add("joint_test.go", hookTest)
	for i := range hooks {
		hook(i, "")
	}
	base := h.git("commit-tree", h.git("write-tree"), "-p", s.Tip, "-m", "Integration hooks")
	var tips [3]string
	var tasks sync.WaitGroup
	for i := range hooks {
		h.git("read-tree", base)
		hook(i, bodies[i])
		tips[i] = h.git("commit-tree", h.git("write-tree"), "-p", base, "-m", hooks[i])
	}
	states := map[string]string{"base": base}
	for i, e := range edges {
		states[string(rune('A'+i))] = tips[i]
		tree, conf := h.merge(pair{Owner: tips[e[0]], Topic: tips[e[1]]})
		if tree == "" {
			panic(conf)
		}
		name := []string{"AB", "AC", "BC"}[i]
		states[name] = h.git("commit-tree", tree, "-p", tips[e[0]], "-p", tips[e[1]], "-m", name)
		full, conf := h.merge(pair{Owner: states[name], Topic: tips[e[2]]})
		if full == "" || i > 0 && full != states["ABC"] {
			panic("order mismatch")
		}
		states["ABC"] = full
	}
	report := controlRun{Source: s, States: map[string]cell{}}
	var lock sync.Mutex
	test := func(name string) {
		tree := h.git("rev-parse", states[name]+"^{tree}")
		v := h.inspect(s.Project, tree, true).Checks
		lock.Lock()
		defer lock.Unlock()
		report.States[name] = cell{tree, checkedTree{v.Status, len(v.Tests), v.Problems, v.Skipped}}
	}
	test("base")
	for _, labels := range [][]string{{"A", "B", "C"}, {"AB", "AC", "BC"}} {
		for _, label := range labels {
			tasks.Add(1)
			go func() { defer tasks.Done(); test(label) }()
		}
		tasks.Wait()
	}
	for n, v := range report.States {
		if v.Package.Status != "pass" {
			panic(n + " control failed")
		}
	}
	test("ABC")
	var scores [2][2][2]bool
	for name, state := range report.States {
		scores[bit(name, "A")][bit(name, "B")][bit(name, "C")] = state.Package.Status == "pass"
	}
	for _, order := range []string{"ABC", "ACB", "BAC", "BCA", "CAB", "CBA"} {
		a := admission{Order: order, Pending: order[2:]}
		prefix := order[:2]
		if prefix[0] > prefix[1] {
			prefix = string(prefix[1]) + string(prefix[0])
		}
		expected := report.States[prefix].Tree
		for _, arm := range []string{"pair", "guard"} {
			ref := "refs/control/" + order + "/" + arm
			h.git("update-ref", ref, expected)
			if scores[1][1][0] && scores[1][0][1] && scores[0][1][1] && (arm == "pair" || scores[1][1][1]) {
				h.git("update-ref", ref, report.States["ABC"].Tree, expected)
			}
			actual := h.git("rev-parse", ref)
			if arm == "pair" {
				a.PairOnly = actual
			} else {
				a.Guarded = actual
			}
		}
		if a.PairOnly != report.States["ABC"].Tree || a.Guarded != expected {
			panic("unexpected admission")
		}
		report.Queue = append(report.Queue, a)
	}
	writeJSON(filepath.Join(out, "control.json"), report)
	fmt.Printf("joint: %+v\n", report.States["ABC"].Package)
}
