package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

func fixture(t *testing.T, name string) []byte {
	t.Helper()
	path := filepath.Join("..", name)
	if name == "results.json" {
		path = filepath.Join("..", "..", name)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return bytes.ReplaceAll(data, []byte("\r\n"), []byte("\n"))
}

func canonical(t *testing.T, data []byte) string {
	t.Helper()
	var obj any
	if err := json.Unmarshal(data, &obj); err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(obj)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func equalJSON(t *testing.T, line int, actual, expected []byte) {
	t.Helper()
	a, b := canonical(t, actual), canonical(t, expected)
	if a == b {
		return
	}
	i := 0
	for i < min(len(a), len(b)) && a[i] == b[i] {
		i++
	}
	context := func(s string) string { return s[max(0, i-35):min(len(s), i+95)] }
	t.Fatalf("record %d byte %d: got %s; want %s", line, i, context(a), context(b))
}

func TestParity(t *testing.T) {
	files, err := generate()
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 20 {
		t.Fatalf("%d outputs", len(files))
	}
	count := 0
	for name, data := range files {
		t.Run(name, func(t *testing.T) {
			want := fixture(t, name)
			switch filepath.Ext(name) {
			case ".csv":
				if !bytes.Equal(want, data) {
					t.Fatalf("CSV mismatch: %s", name)
				}
			case ".json":
				equalJSON(t, 1, data, want)
			case ".jsonl":
				rows := bytes.Split(bytes.TrimSpace(data), []byte("\n"))
				ref := bytes.Split(bytes.TrimSpace(want), []byte("\n"))
				if len(rows) != len(ref) {
					t.Fatalf("got %d records, want %d", len(rows), len(ref))
				}
				count += len(rows)
				for i, row := range rows {
					equalJSON(t, i+1, row, ref[i])
				}
				got, err := readTrace(bytes.NewReader(want))
				if err != nil {
					t.Fatal(err)
				}
				if strings.HasPrefix(name, "traces/all.") {
					sessions, policies := tables(got)
					if !bytes.Equal(asCSV(sessions), files["sessions.csv"]) || !bytes.Equal(asCSV(policies), files["policies.csv"]) {
						t.Fatal("audit from disk differs from simulation")
					}
				}
			default:
				t.Fatal("unrecognized file")
			}
		})
	}
	if count != 1216 {
		t.Errorf("%d records", count)
	}
}

func TestSchedules(t *testing.T) {
	e := simulateAll()
	if len(e.Runs) != 39 {
		t.Fatal(len(e.Runs))
	}
	for i, r := range e.Runs {
		report, err := inspect(events(i/3+1, r.Policy, r.Trace))
		if err != nil {
			t.Fatal(err)
		}
		if report.stored != strings.Join(r.Final, "") || report.lost != strings.Join(r.Lost, "") ||
			report.review != strings.Join(r.Review, "") || report.blocked != indicator(r.Blocked) || report.wait != r.Wait {
			t.Errorf("independent audit disagrees: %+v", report)
		}
	}
	for _, tc := range []struct {
		finish int
		lost   string
	}{{6, "A"}, {8, "B"}} {
		r := simulate("timeout", tc.finish, 0)
		if !slices.Equal(r.Lost, []string{tc.lost}) {
			t.Error(r)
		}
		if !slices.Equal(simulate("fenced", tc.finish, 0).Review, []string{"A"}) {
			t.Error(tc)
		}
	}
	if !simulate("proof_only", 4, absent).Blocked || !simulate("proof_only", absent, absent).Blocked {
		t.Error("granted without proof")
	}
	if !slices.Equal(simulate("fenced", 4, absent).Final, []string{"A", "B"}) {
		t.Error("lost committed write")
	}
	// Tie: the first publication happens at expiry, before the new grant.
	if !slices.Equal(simulate("fenced", expiry, 0).Final, []string{"A", "B"}) {
		t.Error("tie order")
	}
}

func testCase() []record { return events(7, "timeout", simulate("timeout", 6, 0).Trace) }

func TestRetryAndEvidence(t *testing.T) {
	rows := testCase()
	n := len(rows)
	first, err := inspect(rows)
	if err != nil || first.writes != 2 || first.lost != "A" {
		t.Fatal(first, err)
	}
	retry := retryCase(rows)
	got, err := inspect(append(slices.Clone(retry), retry[len(retry)-4], retry[len(retry)-2]))
	if err != nil || got.writes != 3 || got.stored != first.stored || got.lost != first.lost {
		t.Fatal(got, err)
	}
	if original, err := inspect(rows); err != nil || original != first {
		t.Fatal("changed original")
	}
	if _, err := inspect(rows[:n-1]); !errors.Is(err, errMissing) {
		t.Fatal(err)
	}
	other := testCase()[n-4]
	other.Event.Step.Actions[0].Args.Snapshot = []string{"A", "B"}
	for _, pair := range [][]record{{other, rows[n-4]}, {rows[n-4], other}} {
		if _, err := recoverDeliveries(pair); !errors.Is(err, errConflict) {
			t.Fatal(err)
		}
	}
	other.SessionID = "new-session"
	if clean, err := recoverDeliveries([]record{other, rows[n-4], other}); err != nil || len(clean) != 2 {
		t.Fatal(err)
	}
}

func TestFaults(t *testing.T) {
	doc, err := consolidate(testCase())
	if err != nil {
		t.Fatal(err)
	}
	expected, err := auditBatch(doc)
	if err != nil {
		t.Fatal(err)
	}
	n := len(doc)
	slices.Reverse(doc[n-4:])
	if got, err := auditBatch(doc); err != nil || !reflect.DeepEqual(got, expected) {
		t.Fatal(got, err)
	}
	if _, err := auditBatch(append(doc, doc[n-1])); err == nil {
		t.Error("duplicate destination row accepted")
	}
	for i, damage := range []func(*fact){
		func(f *fact) { f.Path = "another-file" },
		func(f *fact) { f.Stored = ptr([]string{"A", "B"}) },
		func(f *fact) { f.Disposition = "review" },
		func(f *fact) { f.Order = 0 },
	} {
		t.Run(fmt.Sprint(i), func(t *testing.T) {
			rows := testCase()
			damage(&rows[len(rows)-1].Extension.Data)
			if _, err := inspect(rows); err == nil {
				t.Fatal("accepted inconsistent destination")
			}
		})
	}
}

func TestMissingFirstGrant(t *testing.T) {
	rows := testCase()
	// Remove both the claim response and the matching grant. Even with no
	// subsequent writes, an empty file must not be certified on this evidence.
	rows = rows[:4]
	b := testCase()[6]
	if b.Event == nil || b.Event.Step == nil || b.Event.Step.Actions[0].Name != claimName {
		t.Fatal("unexpected fixture")
	}
	if _, err := inspect(append(rows, b)); !errors.Is(err, errMissing) {
		t.Fatal(err)
	}
}

func TestNoOverwrite(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "data")
	if err := runCLI(dir, ""); err != nil {
		t.Fatal(err)
	}
	if err := runCLI(dir, ""); !errors.Is(err, os.ErrExist) {
		t.Fatal(err)
	}
}
