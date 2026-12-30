// This command runs a deterministic two-writer experiment or audits this
// lab's ATIF v2 profile. It is not a general ATIF parser or a file lock.
package main

import (
	"bufio"
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
)

func asCSV(rows [][]string) []byte {
	var b bytes.Buffer
	if err := csv.NewWriter(&b).WriteAll(rows); err != nil {
		panic(err)
	}
	return b.Bytes()
}

func jsonLines(rows []record) ([]byte, error) {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	for _, r := range rows {
		if err := enc.Encode(r); err != nil {
			return nil, err
		}
	}
	return b.Bytes(), nil
}

func pair(rows []record) ([]record, []record, error) {
	meta := record{Type: "meta", Meta: &metadata{Version: version, Document: "events"}}
	doc, err := consolidate(rows)
	return slices.Concat([]record{meta}, rows), doc, err
}

func generate() (map[string][]byte, error) {
	e := simulateAll()
	raw, err := json.MarshalIndent(e, "", "  ")
	if err != nil {
		return nil, err
	}
	files := map[string][]byte{"results.json": append(raw, '\n')}
	groups := map[string][]record{}
	exports := map[string][]record{}
	var all []record
	count := map[string]int{}
	for _, r := range e.Runs {
		count[r.Policy]++
		n := count[r.Policy]
		rows := events(n, r.Policy, r.Trace)
		sid := rows[0].SessionID
		groups[sid] = rows
		all = append(all, rows...)
		if n == 7 || n == 10 {
			exports["traces/"+sid] = rows
		}
	}
	exports["traces/all"] = all
	exports["evidence/retry"] = retryCase(groups["q07-timeout"])
	var reports []auditRow
	for name, rows := range exports {
		stream, doc, err := pair(rows)
		if err != nil {
			return nil, err
		}
		if files[name+".atif-e.jsonl"], err = jsonLines(stream); err != nil {
			return nil, err
		}
		if files[name+".atif.jsonl"], err = jsonLines(doc); err != nil {
			return nil, err
		}
		audit, err := auditBatch(doc)
		if err != nil {
			return nil, err
		}
		if name == "traces/all" {
			reports = audit
		}
	}
	checks, err := challenges(groups, reports)
	if err != nil {
		return nil, err
	}
	sessions, policies := tables(reports)
	files["sessions.csv"], files["policies.csv"], files["evidence/challenges.csv"] = asCSV(sessions), asCSV(policies), asCSV(checks)
	return files, nil
}

func readTrace(in io.Reader) ([]auditRow, error) {
	scanner := bufio.NewScanner(in)
	scanner.Buffer(make([]byte, 4096), 8<<20)
	var rows []record
	for scanner.Scan() {
		var r record
		dec := json.NewDecoder(bytes.NewReader(scanner.Bytes()))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&r); err != nil {
			return nil, fmt.Errorf("line %d: %w", len(rows)+1, err)
		}
		if dec.Decode(new(any)) != io.EOF {
			return nil, errors.New("trailing content in record")
		}
		rows = append(rows, r)
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(rows) < 2 || rows[0].Type != "meta" || rows[0].Meta == nil || rows[0].Meta.Version != version {
		return nil, errors.New("expected ATIF v2 header and records")
	}
	if rows[0].Meta.Document == "events" {
		clean, err := recoverDeliveries(rows[1:])
		if err != nil {
			return nil, err
		}
		rows, err = consolidate(clean)
		if err != nil {
			return nil, err
		}
	}
	return auditBatch(rows)
}

func runCLI(output, trace string) error {
	if trace != "" {
		if output != "" {
			return errors.New("choose -audit or -out")
		}
		f, err := os.Open(trace)
		if err != nil {
			return err
		}
		defer f.Close()
		reports, err := readTrace(f)
		if err != nil {
			return err
		}
		rows, _ := tables(reports)
		return csv.NewWriter(os.Stdout).WriteAll(rows)
	}
	files, err := generate()
	if err != nil {
		return err
	}
	if output != "" {
		if err := os.Mkdir(output, 0755); err != nil {
			return fmt.Errorf("use a new output directory: %w", err)
		}
		for name, data := range files {
			path := filepath.Join(output, name)
			if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
				return err
			}
			if err := os.WriteFile(path, data, 0644); err != nil {
				return err
			}
		}
	}
	_, err = os.Stdout.Write(files["policies.csv"])
	return err
}

func main() {
	out := flag.String("out", "", "write the simulation and audit to a new directory")
	trace := flag.String("audit", "", "audit one lab event or consolidated JSONL file, without simulation")
	trials := flag.Int("concurrent", 0, "run two goroutines; repetitions per contention test and policy")
	merges := flag.Int("merge", 0, "compare the guard with owner-mediated three-way merge; runs per edit type and policy")
	source := flag.Bool("git-study", false, "run concurrent edits, Git merges and executable Go tests in temporary repositories")
	flag.Parse()
	if flag.NArg() != 0 || *trials < 0 || *merges < 0 || indicator(*trials > 0)+indicator(*merges > 0)+indicator(*source)+indicator(*trace != "") > 1 {
		flag.Usage()
		os.Exit(2)
	}
	var err error
	if *source {
		err = runGitStudy(*out)
	} else if *merges > 0 {
		err = runMergeStudy(*merges, *out)
	} else if *trials > 0 {
		err = runConcurrent(*trials, *out)
	} else {
		err = runCLI(*out, *trace)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
