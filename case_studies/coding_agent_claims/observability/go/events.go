package main

import (
	"fmt"
	"strings"
	"time"
)

const (
	namespace = "io.github.rbajaj5.claims"
	resource  = "settings.py"
	claimName = "request_claim"
	writeName = "publish_snapshot"
	version   = "ATIF-v2.0"
)

func stamp(t int) string {
	return time.Date(2000, 1, 1, 0, 0, t, 0, time.UTC).Format(time.RFC3339)
}

// Only the fields used by the synthetic two-writer profile. Optional fields
// distinguish absent observations from a reported false, zero, or empty file.
type object = map[string]any
type record struct {
	Type         string      `json:"type"`
	SessionID    string      `json:"session_id,omitempty"`
	TrajectoryID string      `json:"trajectory_id,omitempty"`
	Meta         *metadata   `json:"meta,omitempty"`
	Event        *event      `json:"event,omitempty"`
	Session      *session    `json:"session,omitempty"`
	Trajectory   *trajectory `json:"trajectory,omitempty"`
	Step         *step       `json:"step,omitempty"`
	Extension    *extension  `json:"extension,omitempty"`
}
type metadata struct {
	Version  string    `json:"schema_version"`
	Document string    `json:"document_type"`
	Created  string    `json:"create_time,omitempty"`
	Manifest *manifest `json:"manifest,omitempty"`
}
type manifest struct {
	Sessions     []record `json:"sessions"`
	Trajectories []record `json:"trajectories"`
}
type session struct {
	Title      string              `json:"title"`
	Start      string              `json:"start_time,omitempty"`
	End        string              `json:"end_time,omitempty"`
	Extensions map[string]settings `json:"extensions"`
}
type settings struct {
	Case      int    `json:"case"`
	Policy    string `json:"policy"`
	Horizon   int    `json:"horizon"`
	Synthetic bool   `json:"synthetic"`
	Clock     string `json:"clock"`
}
type trajectory struct {
	Agent     map[string]string `json:"agent,omitempty"`
	Title     string            `json:"title,omitempty"`
	Status    string            `json:"status,omitempty"`
	Start     string            `json:"start_time,omitempty"`
	End       string            `json:"end_time,omitempty"`
	Count     int               `json:"step_count,omitempty"`
	First     int               `json:"first_step_id,omitempty"`
	Ancestors *[]string         `json:"ancestor_trajectory_ids,omitempty"`
	Depth     *int              `json:"trajectory_depth,omitempty"`
}
type event struct {
	ID         string      `json:"event_id"`
	Timestamp  string      `json:"timestamp"`
	Session    *session    `json:"session,omitempty"`
	Trajectory *trajectory `json:"trajectory,omitempty"`
	Step       *step       `json:"step,omitempty"`
	Action     *action     `json:"action,omitempty"`
}
type step struct {
	ID       int                 `json:"step_id,omitempty"`
	EventIDs []string            `json:"event_ids,omitempty"`
	Source   string              `json:"source"`
	Start    string              `json:"start_time,omitempty"`
	End      string              `json:"end_time,omitempty"`
	Content  []map[string]string `json:"content"`
	Actions  []action            `json:"actions"`
	Stop     string              `json:"stop_reason"`
}
type arguments struct {
	Path     string   `json:"path"`
	Epoch    int      `json:"epoch,omitempty"`
	Base     *int     `json:"base_revision,omitempty"`
	Snapshot []string `json:"snapshot,omitempty"`
}
type action struct {
	ID        string              `json:"action_id"`
	EventIDs  []string            `json:"event_ids,omitempty"`
	Name      string              `json:"name,omitempty"`
	Type      string              `json:"type,omitempty"`
	Start     string              `json:"start_time,omitempty"`
	End       string              `json:"end_time,omitempty"`
	Args      *arguments          `json:"arguments,omitempty"`
	Canonical object              `json:"canonical,omitempty"`
	Output    []map[string]string `json:"output,omitempty"`
	Errored   *bool               `json:"errored,omitempty"`
	Error     map[string]string   `json:"error,omitempty"`
}
type extension struct {
	Namespace string `json:"namespace"`
	Data      fact   `json:"data"`
}
type fact struct {
	Order       int       `json:"order"`
	Tick        int       `json:"tick"`
	Path        string    `json:"path"`
	ID          string    `json:"action_id"`
	Kind        string    `json:"kind"`
	Epoch       int       `json:"epoch,omitempty"`
	Base        *int      `json:"base_revision,omitempty"`
	Disposition string    `json:"disposition,omitempty"`
	Stored      *[]string `json:"stored_lines,omitempty"`
}

func ptr[T any](x T) *T { return &x }

func events(n int, policy string, trace []transition) []record {
	sid := fmt.Sprintf("q%02d-%s", n, policy)
	var rows []record
	sequence := 0
	emit := func(t int, actor string, e event) {
		sequence++
		e.ID = fmt.Sprintf("%s-e%d", sid, sequence)
		e.Timestamp = stamp(t)
		r := record{Type: "event", SessionID: sid, Event: &e}
		if actor != "" {
			r.TrajectoryID = sid + "-" + actor
		}
		rows = append(rows, r)
	}
	emit(0, "", event{Session: &session{Title: fmt.Sprintf("Case %02d / %s", n, policy),
		Extensions: map[string]settings{namespace: {n, policy, horizon, true, "One synthetic second per tick; independent time origin per run."}}}})
	for i, label := range []string{"CACHE = True", "RETRY = True"} {
		who := []string{"A", "B"}[i]
		emit(0, who, event{Trajectory: &trajectory{Agent: map[string]string{"name": "simulated-writer-" + who}, Title: "Agent " + who + ": " + label}})
	}
	state := []string{}
	grants := map[string]*arguments{}
	for order, e := range trace {
		t, who := e.tick, e.actor
		tid := sid + "-" + who
		call := func(name string, args *arguments) {
			id := tid + "-" + name
			a := action{ID: id, Type: "tool", Name: name, Start: stamp(t), Args: args}
			if name == writeName {
				a.Canonical = object{"file_write": object{"path": resource, "scope": "workspace", "operation": "edit"}}
			}
			emit(t, who, event{Step: &step{Source: "agent", Content: []map[string]string{{"action_id": id}}, Actions: []action{a}, Stop: "tools"}})
		}
		reply := func(name, text string) {
			failed := text == "rejected"
			a := action{ID: tid + "-" + name, End: stamp(t), Output: []map[string]string{{"text": text}}, Errored: &failed}
			if failed {
				a.Error = map[string]string{"code": "STALE_WRITE", "message": text}
			}
			emit(t, who, event{Action: &a})
			if name == writeName {
				emit(t, who, event{Trajectory: &trajectory{Status: "completed"}})
			}
		}
		f := fact{Order: order, Tick: t, Path: resource}
		switch {
		case e.kind == "queued":
			call(claimName, &arguments{Path: resource})
			continue
		case strings.HasPrefix(e.kind, grant):
			if who == "A" {
				call(claimName, &arguments{Path: resource})
			}
			f.Kind, f.Epoch, f.Base, f.ID = "grant", 1+indicator(who == "B"), ptr(e.base), tid+"-"+claimName
			grants[who] = &arguments{resource, f.Epoch, f.Base, append(append([]string{}, state...), who)}
			reply(claimName, fmt.Sprintf("Grant %d; revision %d", f.Epoch, e.base))
		case e.kind == "published" || e.kind == reject:
			call(writeName, grants[who])
			f.Kind, f.Disposition, f.ID = "write", "review", tid+"-"+writeName
			if e.kind == "published" {
				state = e.lines
				f.Disposition = "accepted"
			}
			f.Stored = ptr(state)
			if who == "B" {
				reply(writeName, "published")
			}
		case strings.HasPrefix(e.kind, response):
			reply(writeName, strings.TrimPrefix(e.kind, response))
			continue
		default:
			panic("unknown simulator transition: " + e.kind)
		}
		rows = append(rows, record{Type: "extension", SessionID: sid, TrajectoryID: tid, Extension: &extension{namespace, f}})
	}
	return rows
}
