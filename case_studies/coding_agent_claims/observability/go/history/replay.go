package main

import (
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"sync"
)

type result struct {
	Project, Merge, Owner, Topic, Base       string
	Left, Right                              testResult
	Tree                                     string      `json:",omitempty"`
	Conflict                                 []string    `json:",omitempty"`
	Combined                                 *testResult `json:",omitempty"`
	MissingTests, OwnerChanged, TopicChanged []string
	RecordedTree                             string
	Decisions                                map[string]string
}

func (h history) merge(p pair) (string, []string) {
	raw, err := h.command("merge-tree", "--write-tree", "--name-only", "--no-messages", p.Owner, p.Topic)
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if err == nil && len(lines) == 1 && len(lines[0]) == 40 {
		return lines[0], nil
	}
	var exit *exec.ExitError
	if errors.As(err, &exit) && exit.ExitCode() == 1 && len(lines) > 1 {
		return "", lines[1:]
	}
	panic(fmt.Sprintf("invalid merge-tree: %s %v", raw, err))
}

var policies = []string{"review", "git", "suite", "test_union", "functions"}

func decide(r result) map[string]string {
	d := map[string]string{"review": "manual"}
	reason := "merge"
	if r.Tree == "" {
		reason = "conflict"
	}
	d["git"] = reason
	if reason == "merge" {
		if r.Left.Status != "pass" || r.Right.Status != "pass" {
			reason = "parent not green"
		} else if r.Combined.Status != "pass" {
			reason = "candidate not green"
		}
	}
	d["suite"] = reason
	if reason == "merge" && len(r.MissingTests) > 0 {
		reason = "missing parent test"
	}
	d["test_union"] = reason
	if reason == "merge" && len(r.OwnerChanged)+len(r.TopicChanged) > 0 {
		reason = "changed function"
	}
	d["functions"] = reason
	return d
}

func (h history) replay(s source, p pair) result {
	r := result{Project: s.Project, Merge: p.Merge, Owner: p.Owner, Topic: p.Topic, Base: p.Base}
	// Workers validate independent parent commits; neither writes the public ref.
	// The coordinator is the sole owner. Its decision refs point to tree objects.
	var a, b snapshot
	var wg sync.WaitGroup
	wg.Add(2)
	go func() { defer wg.Done(); a = h.inspect(s.Project, p.Owner, true) }()
	go func() { defer wg.Done(); b = h.inspect(s.Project, p.Topic, true) }()
	r.Tree, r.Conflict = h.merge(p)
	wg.Wait()
	r.Left, r.Right = a.Checks, b.Checks
	if r.Tree != "" {
		c := h.inspect(s.Project, r.Tree, true)
		base := h.inspect(s.Project, p.Base, false)
		r.Combined = &c.Checks
		r.MissingTests = absent(a.Checks.Tests, b.Checks.Tests, c.Checks.Tests)
		r.OwnerChanged = lost(base.Functions, a.Functions, c.Functions)
		r.TopicChanged = lost(base.Functions, b.Functions, c.Functions)
	}
	r.Decisions = decide(r)
	owner := h.git("rev-parse", p.Owner+"^{tree}")
	for _, policy := range policies {
		ref := "refs/episodes/" + p.Merge + "/" + policy
		h.git("update-ref", ref, owner, strings.Repeat("0", 40))
		want := owner
		if r.Decisions[policy] == "merge" {
			want = r.Tree
			h.git("update-ref", ref, want, owner)
		}
		if h.git("rev-parse", ref) != want {
			panic("ref mismatch")
		}
	}
	// This outcome is deliberately unavailable to all gates.
	r.RecordedTree = h.git("rev-parse", p.Merge+"^{tree}")
	return r
}
