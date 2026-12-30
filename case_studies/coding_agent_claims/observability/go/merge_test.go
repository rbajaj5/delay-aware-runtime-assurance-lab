package main

import (
	"bytes"
	"encoding/json"
	"maps"
	"reflect"
	"testing"
)

func TestMergeOrders(t *testing.T) {
	for _, c := range editCases {
		for _, order := range []string{"A", "B"} {
			for _, automatic := range []bool{false, true} {
				trace := mergeSession(c, automatic, order, false)
				if trace.Events[2].Who != order {
					t.Fatal("wrong order")
				}
				for _, event := range trace.Events {
					if event.Kind == "committed" && (event.Who != "B" || !maps.Equal(event.Stored, c.B)) {
						t.Fatal("unfenced commit", event)
					}
				}
				last := trace.Events[len(trace.Events)-1]
				expected := c.B
				revision, pending := 1, true
				if automatic {
					want := map[string]string{"disjoint": "merged", "identical": "already_applied", "opposite": "key_conflict",
						"delete_edit": "key_conflict", "exclusive": "rule_conflict"}[c.Name]
					if last.Kind != want {
						t.Fatal(c.Name, last.Kind)
					}
					switch c.Name {
					case "disjoint":
						expected = settingsFile{"CACHE": true, "RETRY": true}
						revision = 2
						pending = false
					case "identical":
						pending = false
					}
				}
				if !maps.Equal(last.Stored, expected) || last.Revision != revision || trace.Pending != pending {
					t.Fatal(c.Name, order, trace)
				}
			}
		}
	}
}

func TestResolveRequiresLiveAuthority(t *testing.T) {
	for _, change := range []string{"new owner", "another commit", "old writer"} {
		f := fileStore{current: settingsFile{}}
		old := f.acquire("A")
		owner := f.acquire("B")
		f.save("A", submission{old, settingsFile{"CACHE": true}})
		revision := f.save("B", submission{owner, settingsFile{"RETRY": true}})
		switch change {
		case "new owner":
			f.acquire("C")
		case "another commit":
			fresh := fileClaim{owner.epoch, revision, maps.Clone(f.current)}
			f.save("B", submission{fresh, settingsFile{"RETRY": true, "LOG": true}})
		case "old writer":
			owner = old
		}
		before, rev := maps.Clone(f.current), f.revision
		if got := f.resolve(owner, revision); got != "stale_owner_or_revision" || f.pending == nil ||
			!maps.Equal(f.current, before) || rev != f.revision {
			t.Fatal(change, got)
		}
	}
}

// Nine possible files = absent/false/true for each of two keys. Compare
// every triple against a per-key truth table and forbid partial commits.
func TestAllSmallFiles(t *testing.T) {
	var files []settingsFile
	for i := 0; i < 9; i++ {
		file := settingsFile{}
		if i%3 != 0 {
			file["X"] = i%3 == 2
		}
		if i/3 != 0 {
			file["Y"] = i/3 == 2
		}
		files = append(files, file)
	}
	for i, base := range files {
		for j, proposal := range files {
			for k, current := range files {
				total, conflict := 0, false
				for _, div := range []int{1, 3} {
					a, b, c := i/div%3, j/div%3, k/div%3
					switch {
					case b == a || b == c:
						total += div * c
					case c == a:
						total += div * b
					default:
						conflict = true
					}
				}
				status := "merged"
				if conflict {
					total, status = k, "key_conflict"
				} else if total == k {
					status = "already_applied"
				}
				before := maps.Clone(current)
				got, kind := reconcile(base, proposal, current, false)
				if !maps.Equal(got, files[total]) || kind != status || !maps.Equal(before, current) {
					t.Fatal(i, j, k, kind, got)
				}
			}
		}
	}
}

func TestSavedMergeRuns(t *testing.T) {
	fresh, err := mergeStudy(32)
	if err != nil {
		t.Fatal(err)
	}
	for _, folder := range []string{"merge/", "merge/race/"} {
		var r mergeReport
		if err := json.Unmarshal(fixture(t, folder+"runs.json"), &r); err != nil {
			t.Fatal(err)
		}
		if len(r.Cells) != 20 || r.Repeats != 4096 || !reflect.DeepEqual(r.Scenarios, editCases) {
			t.Fatal(folder)
		}
		counts := map[string]int{}
		for i, c := range r.Cells {
			counts[c.Case+"/"+c.Policy] += c.Count
			expected := fresh.Cells[i]
			expected.Count = c.Count
			if c.Count <= 0 || !reflect.DeepEqual(c, expected) {
				t.Fatal(folder, c)
			}
		}
		for k, n := range counts {
			if n != r.Repeats {
				t.Fatal(k, n)
			}
		}
		if !bytes.Equal(asCSV(r.table()), fixture(t, folder+"orders.csv")) {
			t.Fatal("table mismatch", folder)
		}
	}
}
