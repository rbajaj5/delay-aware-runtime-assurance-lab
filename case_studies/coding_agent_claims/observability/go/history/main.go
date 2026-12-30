package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
)

func main() {
	target := flag.Bool("targeted", false, "generate fixed contract checks for the selected same-function groups")
	only := flag.String("only", "", "comma-separated one-based group IDs for a bounded -same-tests run")
	retry := flag.String("retry", "", "retry only the process timeouts from a previous checks.json")
	suites := flag.String("same-tests", "", "execute or prepare same-function test suites")
	fetch := flag.Bool("deps", false, "only prefetch module dependencies for -same-tests; never execute tests")
	overlap := flag.String("overlap", "", "screen a pinned large history for triples changing the same body")
	full := flag.String("full", "", "test every frozen triple of one project by short name")
	plain := flag.Bool("plain", false, "cobra sensitivity run: compile tests, then launch without arguments")
	era := flag.Bool("era", false, "in -plain, use an April pflag revision for spring cobra triples")
	workers := flag.Int("workers", 6, "maximum concurrent Go test processes in full mode")
	control := flag.Bool("control", false, "execute the constructed pflag registration control")
	triads := flag.Bool("triples", false, "screen independent triples from the pinned histories")
	extend := flag.Bool("expand", false, "Git-only triples on the two additional pins")
	legacy := flag.Bool("legacy", false, "run legacy compatibility check for uuid and mux triples")
	mirrors := flag.String("mirrors", "../.cache/history", "directory with bare mirrors")
	replay := flag.Bool("test-history", false, "execute root package tests on the pinned histories")
	auditInput := flag.String("cross-check", "", "selection.json for separate cross-testing of parent suites")
	late := flag.String("late", "", "runs.json for the delayed publication stress test")
	out := flag.String("out", "", "new output folder")
	flag.Parse()
	if *target && (*suites == "" || *fetch || *only == "" || *retry != "") {
		panic("use -targeted with -same-tests and explicit -only groups")
	}
	if *only != "" && (*suites == "" || *fetch || *retry != "") {
		panic("use -only with -same-tests alone")
	}
	if *retry != "" && (*suites == "" || *fetch) {
		panic("use -retry with -same-tests only")
	}
	if *fetch && *suites == "" {
		panic("use -deps with -same-tests")
	}
	if *plain && *full != "cobra" || *era && !*plain {
		panic("use -plain only with -full cobra")
	}
	if flag.NArg() != 0 || *replay && (*auditInput != "" || *late != "") || *late != "" && *auditInput != "" {
		panic("choose one mode")
	}
	if *out == "" {
		panic("provide -out")
	}
	dir, err := filepath.Abs(*mirrors)
	must(err)
	must(os.Mkdir(*out, 0755))
	root, err := os.MkdirTemp("", "replay-")
	must(err)
	defer os.RemoveAll(root)
	if *suites != "" || *overlap != "" {
		if *full != "" || *control || *triads || *extend || *legacy || *replay || *late != "" || *auditInput != "" {
			panic("use -overlap alone")
		}
		if *suites != "" {
			if *overlap != "" || *workers < 1 || *workers > 8 {
				panic("choose one mode and 1 to 8 workers")
			}
			runSame(root, dir, *out, *suites, *workers, *fetch, *retry, *only, *target)
		} else {
			screenOverlap(root, dir, *out, *overlap)
		}
		return
	}
	if *full != "" {
		if *control || *triads || *extend || *legacy || *replay || *late != "" || *auditInput != "" || *workers < 1 || *workers > 16 {
			panic("use -full alone with 1 to 16 workers")
		}
		runFull(root, dir, *out, *full, *workers, *plain, *era)
		return
	}
	if *control {
		if *triads || *extend || *legacy || *replay || *late != "" || *auditInput != "" {
			panic("choose one mode")
		}
		positive(root, dir, *out)
		return
	}
	if *triads || *extend || *legacy {
		if *late != "" || *auditInput != "" || (*extend && (*triads || *replay)) || (*legacy && (*triads || *extend || *replay)) {
			panic("choose a single replay mode")
		}
		runTriads(root, dir, *out, *replay, *extend, *legacy)
		return
	}
	if *late != "" {
		runLate(root, dir, *out, *late)
		return
	}
	if *auditInput != "" {
		runAudit(root, dir, *out, *auditInput)
		return
	}
	var picked []sample
	for _, s := range sources {
		h := openHistory(root, dir, s)
		sel := selectPairs(h, s)
		picked = append(picked, sel)
		fmt.Println(s.Project, "screened", len(sel.Scanned))
	}
	writeJSON(filepath.Join(*out, "selection.json"), picked)
	if !*replay {
		return
	}
	var runs []result
	for _, s := range picked {
		name := filepath.Base(s.Source.Project)
		h := history{filepath.Join(root, name), filepath.Join(dir, name+".git", "objects")}
		for _, p := range s.Scanned {
			if p.Skip != "" {
				continue
			}
			r := h.replay(s.Source, p)
			runs = append(runs, r)
			fmt.Println(name, r.Merge[:9], r.Left.Status, r.Right.Status, r.Decisions["functions"], r.Tree == r.RecordedTree)
			writeJSON(filepath.Join(*out, "runs.json"), runs)
		}
		writeJSON(filepath.Join(*out, "environment.json"), map[string]string{"go": runtime.Version(), "git": h.git("--version"), "os": runtime.GOOS, "arch": runtime.GOARCH})
	}
}
