package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
)

var (
	errConflict = errors.New("conflicting deliveries")
	errMissing  = errors.New("missing destination evidence; outcome unknown")
)

type actionKey struct{ tid, id string }

// recoverDeliveries operates on this profile only. An extension's order
// belongs to the destination session, not to an individual writer.
func recoverDeliveries(rows []record) ([]record, error) {
	type identity struct {
		session, tid, eventID string
		order                 int
	}
	seen := map[identity]string{}
	clean := make([]record, 0, len(rows))
	for _, r := range rows {
		key := identity{session: r.SessionID, order: -1}
		switch {
		case r.Type == "event" && r.Event != nil && r.Event.ID != "":
			key.tid, key.eventID = r.TrajectoryID, r.Event.ID
		case r.Type == "extension" && r.Extension != nil && r.Extension.Namespace == namespace && r.Extension.Data.Order >= 0:
			key.order = r.Extension.Data.Order
		default:
			return nil, errors.New("unsupported delivery")
		}
		encoded, err := json.Marshal(r)
		if err != nil {
			return nil, err
		}
		if prev, ok := seen[key]; ok {
			if prev != string(encoded) {
				return nil, fmt.Errorf("%w: %v", errConflict, key)
			}
			continue
		}
		seen[key] = string(encoded)
		clean = append(clean, r)
	}
	return clean, nil
}

type worker struct {
	info  trajectory
	steps []step
	byID  map[string]int
}

// Consolidate only this fixture's two peer trajectories and single-tool steps.
// These records are generated from scratch; no SDK or saved output is read.
func consolidate(rows []record) ([]record, error) {
	m := &manifest{}
	var body, extensions []record
	var sessions []string
	grouped := map[string][]record{}
	for _, r := range rows {
		if r.Type == "extension" {
			extensions = append(extensions, r)
			continue
		}
		if r.Event == nil {
			return nil, errors.New("expected event")
		}
		if _, ok := grouped[r.SessionID]; !ok {
			sessions = append(sessions, r.SessionID)
		}
		grouped[r.SessionID] = append(grouped[r.SessionID], r)
	}
	for _, sid := range sessions {
		workers := map[string]*worker{}
		var order []string
		var info *session
		for _, r := range grouped[sid] {
			e, tid := r.Event, r.TrajectoryID
			w := workers[tid]
			switch {
			case e.Session != nil:
				if info != nil {
					return nil, errors.New("duplicate session")
				}
				info = ptr(*e.Session)
			case e.Trajectory != nil && e.Trajectory.Agent != nil:
				if w != nil {
					return nil, errors.New("duplicate worker")
				}
				header := *e.Trajectory
				header.Status, header.First = "running", 1
				workers[tid] = &worker{info: header, byID: map[string]int{}}
				order = append(order, tid)
			case w == nil || w.info.Status == "completed":
				return nil, errors.New("missing or closed worker")
			case e.Step != nil:
				s := *e.Step
				if len(s.Actions) != 1 || len(s.Content) != 1 || s.Actions[0].ID != s.Content[0]["action_id"] {
					return nil, errors.New("expected one matching tool action")
				}
				a := s.Actions[0]
				if _, ok := w.byID[a.ID]; ok {
					return nil, errors.New("duplicate action")
				}
				w.byID[a.ID] = len(w.steps)
				s.ID, s.EventIDs = len(w.steps)+1, []string{e.ID}
				s.Start, s.End = e.Timestamp, e.Timestamp
				s.Content = []map[string]string{{"action_id": a.ID, "type": "action"}}
				a.EventIDs = []string{e.ID}
				if a.Canonical != nil {
					a.Canonical = maps.Clone(a.Canonical)
					a.Canonical["type"] = "file_write"
				}
				s.Actions = []action{a}
				w.steps = append(w.steps, s)
			case e.Action != nil:
				p := e.Action
				idx, ok := w.byID[p.ID]
				if !ok || len(p.Output) != 1 || p.Errored == nil {
					return nil, errors.New("invalid tool reply")
				}
				s := &w.steps[idx]
				a := &s.Actions[0]
				if a.End != "" {
					return nil, errors.New("duplicate reply")
				}
				s.End, a.End, a.Errored, a.Error = p.End, p.End, p.Errored, p.Error
				a.EventIDs = append(a.EventIDs, e.ID)
				a.Output = []map[string]string{{"type": "text", "text": p.Output[0]["text"]}}
			case e.Trajectory != nil && e.Trajectory.Status == "completed":
				w.info.Status = "completed"
			default:
				return nil, errors.New("unsupported event")
			}
		}
		if info == nil || len(order) != 2 {
			return nil, errors.New("expected a session with two workers")
		}
		for _, tid := range order {
			w := workers[tid]
			t := w.info
			t.Count = len(w.steps)
			if t.Count == 0 {
				return nil, errors.New("missing claim")
			}
			t.Start, t.End = w.steps[0].Start, w.steps[t.Count-1].End
			if info.Start == "" || info.Start > t.Start {
				info.Start = t.Start
			}
			info.End = max(info.End, t.End)
			short := t
			short.Title = ""
			m.Trajectories = append(m.Trajectories, record{Type: "trajectory", SessionID: sid, TrajectoryID: tid, Trajectory: &short})
			t.Depth, t.Ancestors = ptr(0), ptr([]string{})
			body = append(body, record{Type: "trajectory", SessionID: sid, TrajectoryID: tid, Trajectory: &t})
			for i := range w.steps {
				body = append(body, record{Type: "step", SessionID: sid, TrajectoryID: tid, Step: &w.steps[i]})
			}
		}
		m.Sessions = append(m.Sessions, record{Type: "session", SessionID: sid, Session: info})
	}
	meta := record{Type: "meta", Meta: &metadata{version, "trajectories", stamp(0), m}}
	return slices.Concat([]record{meta}, m.Sessions, body, extensions), nil
}
