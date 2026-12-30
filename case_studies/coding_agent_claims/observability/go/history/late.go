package main

import (
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
)

type delivery struct {
	Project, Merge, Next, Status string
	Changed                      []string
	Blind, Checked               string
}

// Fault injection, not observed production timing. Let the next real
// mainline commit arrive after validation and before a late publication.
// Only disposable refs are updated. Both arms start from identical history.
func runLate(root, dir, out, in string) {
	data, err := os.ReadFile(in)
	must(err)
	var runs []result
	must(json.Unmarshal(data, &runs))
	var events []delivery
	for _, s := range sources {
		h := openHistory(root, dir, s)
		order := strings.Fields(h.git("rev-list", "--first-parent", s.Tip))
		for _, r := range runs {
			if r.Project != s.Project {
				continue
			}
			d := delivery{Project: r.Project, Merge: r.Merge, Status: "conflict"}
			j := slices.Index(order, r.Merge)
			if j < 0 || h.git("rev-parse", r.Merge+"^1") != r.Owner {
				panic("unknown merge")
			}
			if r.Tree != "" {
				if h.git("rev-parse", r.Merge+"^{tree}") != r.Tree {
					panic("do not substitute a different tree")
				}
				if j == 0 {
					d.Status = "tip"
				} else {
					d.Next = order[j-1]
					d.Status = "injected"
					d.Changed = changes(h, r.Merge, d.Next)
					for _, mode := range []string{"blind", "checked"} {
						ref := "refs/delivery/" + mode + "/" + r.Merge
						h.git("update-ref", ref, r.Owner, strings.Repeat("0", 40))
						h.git("update-ref", ref, d.Next, r.Owner)
						if mode == "blind" {
							h.git("update-ref", ref, r.Merge)
							d.Blind = h.git("rev-parse", ref)
							if d.Blind != r.Merge {
								panic("blind arm failed")
							}
						} else {
							_, err := h.command("update-ref", ref, r.Merge, r.Owner)
							var e *exec.ExitError
							if !errors.As(err, &e) || !strings.Contains(err.Error(), "but expected") {
								panic("expected revision mismatch")
							}
							d.Checked = h.git("rev-parse", ref)
							if d.Checked != d.Next {
								panic("late write accepted")
							}
						}
					}
				}
			}
			events = append(events, d)
		}
	}
	if len(events) != len(runs) {
		panic("missing deliveries")
	}
	writeJSON(filepath.Join(out, "delivery.json"), events)
}
