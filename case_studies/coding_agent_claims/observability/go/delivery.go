package main

import (
	"errors"
	"fmt"
	"slices"
	"strings"
)

func inspect(rows []record) (auditRow, error) {
	clean, err := recoverDeliveries(rows)
	if err != nil {
		return auditRow{}, err
	}
	doc, err := consolidate(clean)
	if err != nil {
		return auditRow{}, err
	}
	reports, err := auditBatch(doc)
	if err != nil {
		return auditRow{}, err
	}
	if len(reports) != 1 {
		return auditRow{}, errors.New("expected one session")
	}
	return reports[0], nil
}

func challenges(groups map[string][]record, reports []auditRow) ([][]string, error) {
	checks := [][]string{strings.Split("session,trajectory,action,disposition,observed_calls,recovered_calls,replay,missing,conflict", ",")}
	for _, ref := range reports {
		rows := groups[ref.sid]
		calls := map[actionKey]record{}
		for _, r := range rows {
			if r.Event != nil && r.Event.Step != nil {
				a := r.Event.Step.Actions[0]
				if a.Name == writeName {
					calls[actionKey{r.TrajectoryID, a.ID}] = r
				}
			}
		}
		if len(calls) != ref.writes {
			return nil, errors.New("write coverage mismatch")
		}
		for i, r := range rows {
			if r.Extension == nil || r.Extension.Data.Kind != "write" {
				continue
			}
			f := r.Extension.Data
			k := actionKey{r.TrajectoryID, f.ID}
			call, ok := calls[k]
			if !ok {
				return nil, errors.New("missing call")
			}
			delete(calls, k)
			replay := append(slices.Clone(rows), call, r)
			actual, err := inspect(replay)
			if err != nil || actual != ref {
				return nil, fmt.Errorf("replayed %s changed audit: %v", f.ID, err)
			}
			missing := slices.Delete(slices.Clone(rows), i, i+1)
			if _, err := inspect(missing); !errors.Is(err, errMissing) {
				return nil, fmt.Errorf("missing %s: %v", f.ID, err)
			}
			f.Stored = ptr(append(slices.Clone(*f.Stored), "unexpected"))
			conflict := r
			conflict.Extension = &extension{namespace, f}
			if _, err := inspect(append(slices.Clone(rows), conflict)); !errors.Is(err, errConflict) {
				return nil, fmt.Errorf("conflicting %s: %v", f.ID, err)
			}
			checks = append(checks, cells(ref.sid, r.TrajectoryID, f.ID, f.Disposition, ref.writes+1, actual.writes, "unchanged", "unknown", "rejected"))
		}
		if len(calls) != 0 {
			return nil, errors.New("untested write")
		}
	}
	return checks, nil
}

// Add a real second attempt for B. Reuse the same payload, not the action
// or destination identity. Never add this counterfactual to the matched batch.
func retryCase(rows []record) []record {
	n := len(rows)
	call, reply, end, write := rows[n-4], rows[n-3], rows[n-2], rows[n-1]
	call.Event = ptr(*call.Event)
	call.Event.Step = ptr(*call.Event.Step)
	reply.Event = ptr(*reply.Event)
	reply.Event.Action = ptr(*reply.Event.Action)
	end.Event = ptr(*end.Event)
	write.Extension = ptr(*write.Extension)
	a := call.Event.Step.Actions[0]
	a.ID += "-retry"
	a.Start = stamp(8)
	call.Event.Step.Actions = []action{a}
	call.Event.Step.Content = []map[string]string{{"action_id": a.ID}}
	reply.Event.Action.ID = a.ID
	reply.Event.Action.End = stamp(8)
	for _, e := range []*event{call.Event, reply.Event} {
		e.ID += "-retry"
		e.Timestamp = stamp(8)
	}
	end.Event.Timestamp = stamp(8)
	f := &write.Extension.Data
	f.Tick, f.ID = 8, a.ID
	f.Order++
	return append(slices.Clone(rows[:n-2]), rows[n-1], call, reply, write, end)
}
