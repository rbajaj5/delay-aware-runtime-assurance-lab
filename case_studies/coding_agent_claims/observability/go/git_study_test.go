package main

import (
	"bytes"
	"encoding/json"
	"reflect"
	"slices"
	"testing"
)

func TestSourceEvidence(t *testing.T) {
	var saved sourceReport
	if err := json.Unmarshal(fixture(t, "git-results/runs.json"), &saved); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(asCSV(saved.table()), fixture(t, "git-results/summary.csv")) {
		t.Fatal("summary mismatch")
	}
	pairs := sourcePairs()
	if len(saved.Cases) != len(pairs) {
		t.Fatal("missing pairs")
	}
	reasons := []string{"merge", "merge", "merge", "merge", "merge", "text_conflict", "build", "suite", "intent", "contract"}
	for i, x := range saved.Cases {
		if !reflect.DeepEqual(pairs[i], x.Pair) {
			t.Fatal(x.Pair.Name)
		}
		if !slices.Equal(x.Order, []string{"A", "B"}) && !slices.Equal(x.Order, []string{"B", "A"}) {
			t.Fatal(x.Order)
		}
		for j, b := range x.Branches {
			if b.Before.all() || !b.Checks.all() || !b.Checks.Pass["TestIntent"+[]string{"A", "B"}[j]] || b.SHA == x.Base {
				t.Fatalf("invalid branch controls: %s", x.Pair.Name)
			}
		}
		if !x.OwnerAudit.all() || len(x.Decisions) != len(sourcePolicies) {
			t.Fatal(x.Pair.Name)
		}
		if x.Merge != "" {
			if x.Candidate == nil || x.MergeAudit == nil || len(x.Conflict) != 0 {
				t.Fatal(x.Pair.Name)
			}
			if _, ok := x.Candidate.Pass["TestDepthBoundary"]; ok {
				t.Fatal("holdout leaked")
			}
			for name, pass := range x.Candidate.Pass {
				v, ok := x.MergeAudit.Pass[name]
				if !ok || pass != v {
					t.Fatal(x.Pair.Name, name)
				}
			}
		} else if len(x.Conflict) == 0 || x.Candidate != nil {
			t.Fatal("missing conflict evidence")
		}
		for j, d := range x.Decisions {
			if d.Policy != sourcePolicies[j] || d.Reason != decide(d.Policy, x.Candidate) || d.Review != (d.Reason != "merge") {
				t.Fatal(d)
			}
			sha, check := x.Merge, x.MergeAudit
			if d.Review {
				sha, check = x.Branches[1].SHA, &x.OwnerAudit
			}
			if sha == "" || d.Published != sha || d.Broken == check.suite() ||
				d.LostB != (check.Builds && !check.Pass["TestIntentB"]) ||
				d.UnmetA != (!d.Review && check.Builds && !check.Pass["TestIntentA"]) ||
				d.HoldoutFailed != (check.Builds && (!check.Pass["TestNonemptyRoutes"] || !check.Pass["TestDepthBoundary"])) {
				t.Fatal(d)
			}
			if d.Policy == "contract" && (!check.all() || d.Reason != reasons[i]) {
				t.Fatal(d)
			}
		}
	}
}

func TestStaleGitAuthority(t *testing.T) {
	dest := gitDestination{epoch: 2, owner: "B", staged: "A"}
	r := sourceResult{Branches: [2]branchResult{{SHA: "A"}, {SHA: "B"}}}
	if err := dest.selectRefs("", 1, &r); err == nil || len(r.Decisions) > 0 {
		t.Fatal("expired epoch promoted")
	}
}

func TestGitRefChanged(t *testing.T) {
	r := repo(t.TempDir())
	if _, err := r.git("init", "-q", "-b", "owner"); err != nil {
		t.Fatal(err)
	}
	if err := r.write("file", []byte("latest")); err != nil {
		t.Fatal(err)
	}
	if _, err := r.git("add", "file"); err != nil {
		t.Fatal(err)
	}
	latest, err := r.commit("latest")
	if err != nil {
		t.Fatal(err)
	}
	if _, err = r.git("update-ref", "refs/decisions/review", latest); err != nil {
		t.Fatal(err)
	}
	if _, err = r.git("update-ref", "refs/decisions/git_only", latest); err != nil {
		t.Fatal(err)
	}
	if err = r.write("file", []byte("another writer")); err != nil {
		t.Fatal(err)
	}
	if _, err = r.git("add", "file"); err != nil {
		t.Fatal(err)
	}
	changed, err := r.commit("changed")
	if err != nil {
		t.Fatal(err)
	}
	if _, err = r.git("update-ref", "refs/decisions/git_only", changed); err != nil {
		t.Fatal(err)
	}
	dest := gitDestination{epoch: 2, owner: latest, staged: "A"}
	candidate := sourceResult{Branches: [2]branchResult{{SHA: "A"}, {SHA: latest}}, Merge: latest, Candidate: &checks{Builds: true}}
	if err = dest.selectRefs(r, 2, &candidate); err == nil {
		t.Fatal("stale revision accepted")
	}
	got, err := r.git("rev-parse", "refs/decisions/git_only")
	if err != nil || got != changed {
		t.Fatal("third-party update lost", err)
	}
}
