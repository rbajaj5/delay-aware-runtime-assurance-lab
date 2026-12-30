package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
)

var sourcePolicies = []string{"review", "git_only", "suite", "intents", "contract"}

type sourceDecision struct {
	Policy        string `json:"policy"`
	Published     string `json:"published"`
	Review        bool   `json:"review"`
	Reason        string `json:"reason"`
	Broken        bool   `json:"build_or_suite_failure"`
	LostB         bool   `json:"lost_owner_behavior"`
	UnmetA        bool   `json:"accepted_patch_unmet"`
	HoldoutFailed bool   `json:"holdout_failed"`
}
type sourceResult struct {
	Pair       sourcePair       `json:"pair"`
	Base       string           `json:"base"`
	Order      []string         `json:"submission_order"`
	Branches   [2]branchResult  `json:"branches"`
	Merge      string           `json:"merge,omitempty"`
	Conflict   []string         `json:"conflict,omitempty"`
	Candidate  *checks          `json:"candidate,omitempty"`
	OwnerAudit checks           `json:"owner_audit"`
	MergeAudit *checks          `json:"merge_audit,omitempty"`
	Decisions  []sourceDecision `json:"decisions"`
}
type sourceReport struct {
	Go       string         `json:"go"`
	Git      string         `json:"git"`
	Platform string         `json:"platform"`
	Cases    []sourceResult `json:"cases"`
}

// The proposal and owner gates receive the same candidate. The holdout
// results do not exist until every policy has selected its destination ref.
func decide(policy string, c *checks) string {
	if policy == "review" {
		return "manual"
	}
	if c == nil {
		return "text_conflict"
	}
	if policy == "git_only" {
		return "merge"
	}
	if !c.Builds {
		return "build"
	}
	if !c.suite() {
		return "suite"
	}
	if policy == "suite" {
		return "merge"
	}
	if !c.Pass["TestIntentA"] || !c.Pass["TestIntentB"] {
		return "intent"
	}
	if policy == "intents" {
		return "merge"
	}
	if policy != "contract" {
		panic("unknown policy")
	}
	if !c.Pass["TestFullQueue"] {
		return "contract"
	}
	return "merge"
}

// Model an authoritative epoch plus a Git compare-and-swap. All refs are
// private to this experiment; nothing edits the calling repository.
type gitDestination struct {
	mu     sync.Mutex
	epoch  int
	staged string
	owner  string
	order  []string
}

func (d *gitDestination) submit(who string, claim int, sha string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if claim == d.epoch {
		d.owner = sha
	} else {
		d.staged = sha
	}
	d.order = append(d.order, who)
}

func (d *gitDestination) selectRefs(r repo, epoch int, x *sourceResult) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if epoch != d.epoch || d.owner != x.Branches[1].SHA || d.staged != x.Branches[0].SHA {
		return fmt.Errorf("claim changed while testing")
	}
	for _, policy := range sourcePolicies {
		ref := "refs/decisions/" + policy
		reason := decide(policy, x.Candidate)
		if reason == "merge" {
			if _, err := r.git("update-ref", ref, x.Merge, d.owner); err != nil {
				return err
			}
		}
		actual, err := r.git("rev-parse", ref)
		if err != nil {
			return err
		}
		if (reason == "merge" && actual != x.Merge) || (reason != "merge" && actual != d.owner) {
			return fmt.Errorf("unexpected decision ref for %s", policy)
		}
		x.Decisions = append(x.Decisions, sourceDecision{Policy: policy, Published: actual, Review: reason != "merge", Reason: reason})
	}
	return nil
}

func runSourcePair(pair sourcePair, reverse bool) (sourceResult, error) {
	x := sourceResult{Pair: pair}
	root, err := os.MkdirTemp("", "claims-git-")
	if err != nil {
		return x, err
	}
	defer os.RemoveAll(root)
	main := repo(root)
	if _, err = main.git("init", "-q", "-b", "base"); err != nil {
		return x, err
	}
	if err = main.write("go.mod", []byte("module example.invalid/dispatch\n\ngo 1.22\n")); err != nil {
		return x, err
	}
	if err = main.install("policy.go", "route.go", "dispatch_test.go"); err != nil {
		return x, err
	}
	if _, err = main.git("add", "go.mod", "policy.go", "route.go", "dispatch_test.go"); err != nil {
		return x, err
	}
	if x.Base, err = main.commit("Dispatch base"); err != nil {
		return x, err
	}
	if base, err := main.test("TestRetryBudget", "TestQueue", "TestOrdinaryRoute"); err != nil || !base.all() {
		return x, fmt.Errorf("base suite: %+v %v", base, err)
	}
	var dirs [2]repo
	for i, who := range []string{"A", "B"} {
		dirs[i] = repo(filepath.Join(root, "writer"+who))
		if _, err = main.git("worktree", "add", "-q", "-b", "writer"+who, string(dirs[i]), x.Base); err != nil {
			return x, err
		}
	}

	// Create the two source changes in parallel, then release both
	// submissions at a second barrier after B has taken ownership.
	w := writers{a: make(chan task), b: make(chan task), ready: make(chan struct{}), done: make(chan struct{})}
	dest := gitDestination{epoch: 1}
	var failures [2]error
	for i, who := range []string{"A", "B"} {
		w.launch([]chan task{w.a, w.b}[i], func(job task) {
			switch job.op {
			case saveFile:
				x.Branches[i], failures[i] = dirs[i].edit(who, []change{pair.A, pair.B}[i])
			case resolvePatch:
				dest.submit(who, i+1, x.Branches[i].SHA)
			}
		})
	}
	defer func() { close(w.a); close(w.b); w.wg.Wait() }()
	w.contest(0, saveFile, "", false)
	for _, e := range failures {
		if e != nil {
			return x, e
		}
	}
	dest.epoch = 2
	gate := make(chan struct{})
	readyOrder := []chan task{w.a, w.b}
	if reverse {
		readyOrder[0], readyOrder[1] = readyOrder[1], readyOrder[0]
	}
	for _, ch := range readyOrder {
		ch <- task{op: resolvePatch, gate: gate}
		<-w.ready
	}
	close(gate)
	<-w.done
	<-w.done
	x.Order = dest.order
	if dest.owner != x.Branches[1].SHA || dest.staged != x.Branches[0].SHA {
		return x, fmt.Errorf("invalid submission order")
	}
	for _, p := range sourcePolicies {
		if _, err = main.git("update-ref", "refs/decisions/"+p, dest.owner); err != nil {
			return x, err
		}
	}
	if _, err = main.git("switch", "-q", "--detach", dest.owner); err != nil {
		return x, err
	}
	x.Merge, x.Conflict, err = main.merge(dest.staged)
	if err != nil {
		return x, err
	}
	if x.Merge != "" {
		parents, err := main.git("show", "-s", "--format=%P", x.Merge)
		if err != nil || parents != dest.owner+" "+dest.staged {
			return x, fmt.Errorf("wrong merge parents: %s", parents)
		}
		for _, c := range []struct {
			who string
			p   change
		}{{"A", pair.A}, {"B", pair.B}} {
			if err = main.write("intent_"+c.who+"_test.go", c.p.intentTest(c.who)); err != nil {
				return x, err
			}
		}
		if err = main.install("contract_test.go"); err != nil {
			return x, err
		}
		tests, err := main.test("TestRetryBudget", "TestQueue", "TestOrdinaryRoute", "TestIntentA", "TestIntentB", "TestFullQueue")
		if err != nil {
			return x, err
		}
		x.Candidate = &tests
	}
	if err = dest.selectRefs(main, 2, &x); err != nil {
		return x, err
	}
	// Recheck each unique selected tree after adding the withheld tests.
	audit := func(r repo) (checks, error) {
		if err := r.install("holdout_test.go"); err != nil {
			return checks{}, err
		}
		return r.test("TestNonemptyRoutes", "TestDepthBoundary", "TestIntentB")
	}
	x.OwnerAudit, err = audit(dirs[1])
	if err != nil {
		return x, err
	}
	if !x.OwnerAudit.all() {
		return x, fmt.Errorf("bad owner control: %+v", x.OwnerAudit)
	}
	if x.Merge != "" {
		a, err := audit(main)
		if err != nil {
			return x, err
		}
		x.MergeAudit = &a
	}
	for i, d := range x.Decisions {
		a := x.OwnerAudit
		if !d.Review {
			a = *x.MergeAudit
		}
		d.Broken = !a.suite()
		d.LostB = a.Builds && !a.Pass["TestIntentB"]
		d.UnmetA = !d.Review && a.Builds && !a.Pass["TestIntentA"]
		d.HoldoutFailed = a.Builds && (!a.Pass["TestNonemptyRoutes"] || !a.Pass["TestDepthBoundary"])
		x.Decisions[i] = d
	}
	return x, nil
}

func (r sourceReport) table() [][]string {
	rows := [][]string{strings.Split("policy,cases,reviews,merged,build_or_suite_failure,owner_behavior_lost,merged_intent_unmet,holdout_failed", ",")}
	for i, p := range sourcePolicies {
		reviews, broken, lost, unmet, held := 0, 0, 0, 0, 0
		for _, x := range r.Cases {
			d := x.Decisions[i]
			reviews += indicator(d.Review)
			broken += indicator(d.Broken)
			lost += indicator(d.LostB)
			unmet += indicator(d.UnmetA)
			held += indicator(d.HoldoutFailed)
		}
		rows = append(rows, cells(p, len(r.Cases), reviews, len(r.Cases)-reviews, broken, lost, unmet, held))
	}
	return rows
}

func runGitStudy(out string) error {
	if out != "" {
		if err := os.Mkdir(out, 0755); err != nil {
			return err
		}
	}
	dir, err := os.Getwd()
	if err != nil {
		return err
	}
	git, err := repo(dir).git("--version")
	if err != nil {
		return err
	}
	report := sourceReport{Go: runtime.Version(), Git: git, Platform: runtime.GOOS + "/" + runtime.GOARCH}
	for i, p := range sourcePairs() {
		result, err := runSourcePair(p, i%2 == 1)
		if err != nil {
			return fmt.Errorf("%s: %w", p.Name, err)
		}
		report.Cases = append(report.Cases, result)
		fmt.Println(p.Name, result.Order, result.Decisions[len(sourcePolicies)-1].Reason)
	}
	table := asCSV(report.table())
	if out != "" {
		b, err := json.MarshalIndent(report, "", "  ")
		if err != nil {
			return err
		}
		if err = os.WriteFile(filepath.Join(out, "runs.json"), append(b, '\n'), 0644); err != nil {
			return err
		}
		if err = os.WriteFile(filepath.Join(out, "summary.csv"), table, 0644); err != nil {
			return err
		}
	}
	_, err = os.Stdout.Write(table)
	return err
}
