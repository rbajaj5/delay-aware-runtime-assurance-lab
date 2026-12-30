package main

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"
)

type auditRow struct {
	sid, policy                                      string
	number, writes, errors, unanswered, twoSuccesses int
	staleGrant, staleBase                            string
	oldFresh                                         int
	lost, review, stored                             string
	blocked, wait                                    int
}

func auditSession(rows []record) (auditRow, error) {
	var out auditRow
	var cfg settings
	actors := map[string]string{}
	actions := map[actionKey]action{}
	claims := map[string]action{}
	var ops []record
	for _, r := range rows {
		if out.sid == "" {
			out.sid = r.SessionID
		}
		if r.SessionID == "" || out.sid != r.SessionID {
			return out, errors.New("ambiguous session")
		}
		switch r.Type {
		case "session":
			if r.Session == nil || cfg.Policy != "" {
				return out, errors.New("invalid session")
			}
			cfg = r.Session.Extensions[namespace]
			out.policy, out.number = cfg.Policy, cfg.Case
		case "trajectory":
			if r.Trajectory == nil || actors[r.TrajectoryID] != "" {
				return out, errors.New("invalid trajectory")
			}
			actors[r.TrajectoryID] = strings.TrimPrefix(r.Trajectory.Agent["name"], "simulated-writer-")
		case "extension":
			if r.Extension == nil || r.Extension.Namespace != namespace {
				return out, errors.New("not a claims record")
			}
			ops = append(ops, r)
		case "step":
			if r.Step == nil || len(r.Step.Actions) != 1 {
				return out, errors.New("expected one action")
			}
			a := r.Step.Actions[0]
			k := actionKey{r.TrajectoryID, a.ID}
			if _, seen := actions[k]; seen || a.ID == "" || a.Args == nil || a.Args.Path != resource {
				return out, errors.New("duplicate or invalid action")
			}
			if (len(a.Output) > 0) != (a.Errored != nil) {
				return out, errors.New("incomplete response")
			}
			actions[k] = a
		default:
			return out, errors.New("not a trajectory record")
		}
	}
	if len(actors) != 2 || !cfg.Synthetic || cfg.Horizon < 1 || cfg.Case < 1 || !slices.Contains(policies, cfg.Policy) {
		return out, errors.New("wrong experiment profile")
	}
	expected := map[actionKey]bool{}
	for k, a := range actions {
		who := actors[k.tid]
		if who != "A" && who != "B" {
			return out, errors.New("unknown writer")
		}
		switch a.Name {
		case claimName:
			if _, ok := claims[who]; ok {
				return out, errors.New("duplicate claim")
			}
			claims[who] = a
			if a.Errored != nil {
				expected[k] = true
			}
		case writeName:
			if a.Canonical["type"] != "file_write" || a.Args.Base == nil {
				return out, errors.New("invalid write")
			}
			expected[k] = true
			out.writes++
			if a.Errored == nil {
				out.unanswered++
			} else if *a.Errored {
				out.errors++
			}
		default:
			return out, errors.New("unknown tool")
		}
	}
	if len(claims) != 2 {
		return out, errors.New("missing claim")
	}
	// Check coverage before replay: a missing first commit can make a later grant look invalid.
	for _, r := range ops {
		k := actionKey{r.TrajectoryID, r.Extension.Data.ID}
		if !expected[k] {
			return out, errors.New("unmatched or repeated destination operation")
		}
		delete(expected, k)
	}
	if len(expected) > 0 || claims["A"].Errored == nil {
		return out, errMissing
	}
	slices.SortFunc(ops, func(x, y record) int { return cmp.Compare(x.Extension.Data.Order, y.Extension.Data.Order) })
	grants := map[string]fact{}
	oldTick, oldOrder, epoch, rev := -1, -1, 0, 0
	var stored []string
	for _, r := range ops {
		f := r.Extension.Data
		a := actions[actionKey{r.TrajectoryID, f.ID}]
		who := actors[r.TrajectoryID]
		if f.Order <= oldOrder || f.Tick < 0 || f.Tick < oldTick || f.Tick > cfg.Horizon || f.Path != resource {
			return out, errors.New("invalid destination ordering or resource")
		}
		oldOrder, oldTick = f.Order, f.Tick
		if f.Kind == "grant" {
			if a.Name != claimName || a.Errored == nil || *a.Errored || f.Base == nil || *f.Base != rev || f.Epoch <= epoch {
				return out, errors.New("inconsistent grant")
			}
			grants[who], epoch = f, f.Epoch
			continue
		}
		g, ok := grants[who]
		if !ok || a.Name != writeName || f.Kind != "write" || a.Args.Epoch != g.Epoch || *a.Args.Base != *g.Base || f.Stored == nil {
			return out, errors.New("unmatched write")
		}
		stale := epoch != g.Epoch
		outdated := rev != *g.Base
		out.oldFresh += indicator(stale && !outdated)
		accepted := f.Disposition == "accepted"
		if (!accepted && f.Disposition != "review") || (a.Errored != nil && *a.Errored == accepted) {
			return out, errors.New("invalid disposition or response mismatch")
		}
		if !accepted {
			if !slices.Equal(stored, *f.Stored) {
				return out, errors.New("rejection changed file")
			}
			out.review += who
			continue
		}
		if !slices.Equal(*f.Stored, a.Args.Snapshot) {
			return out, errors.New("wrong stored snapshot")
		}
		if stale && out.staleGrant == "" {
			out.staleGrant = strconv.Itoa(f.Tick)
		}
		if outdated && out.staleBase == "" {
			out.staleBase = strconv.Itoa(f.Tick)
		}
		for _, line := range stored {
			if !slices.Contains(*f.Stored, line) {
				out.lost += line
			}
		}
		rev++
		stored = *f.Stored
	}
	out.stored = strings.Join(stored, "")
	out.twoSuccesses = indicator(out.writes-out.unanswered == 2 && out.errors == 0)
	start, err := time.Parse(time.RFC3339, claims["A"].Start)
	if err != nil {
		return out, err
	}
	b, err := time.Parse(time.RFC3339, claims["B"].Start)
	if err != nil {
		return out, err
	}
	end := cfg.Horizon
	if grant, ok := grants["B"]; ok {
		end = grant.Tick
	} else {
		out.blocked = 1
	}
	out.wait = end - int(b.Sub(start)/time.Second)
	return out, nil
}

func auditBatch(doc []record) ([]auditRow, error) {
	if len(doc) < 2 || doc[0].Type != "meta" || doc[0].Meta == nil || doc[0].Meta.Version != version || doc[0].Meta.Document != "trajectories" {
		return nil, errors.New("expected consolidated ATIF v2")
	}
	groups := map[string][]record{}
	var ids []string
	for _, r := range doc[1:] {
		if _, ok := groups[r.SessionID]; !ok {
			ids = append(ids, r.SessionID)
		}
		groups[r.SessionID] = append(groups[r.SessionID], r)
	}
	slices.Sort(ids)
	var reports []auditRow
	for _, id := range ids {
		report, err := auditSession(groups[id])
		if err != nil {
			return nil, fmt.Errorf("%s: %w", id, err)
		}
		reports = append(reports, report)
	}
	return reports, nil
}

func cells(values ...any) []string {
	row := make([]string, len(values))
	for i, v := range values {
		row[i] = fmt.Sprint(v)
	}
	return row
}

func tables(reports []auditRow) ([][]string, [][]string) {
	sessions := [][]string{strings.Split("session,case,policy,writes,errors,unanswered,two_successes,stale_grant_accepted,stale_base_accepted,old_grant_matching_base,lost,review,blocked,wait,stored", ",")}
	summary := [][]string{strings.Split("policy,sessions,write_attempts,error_receipts,no_receipt,both_returned_success,loss_despite_two_successes,old_claim_fresh_base,old_claim_accepted,lost_edits,review,blocked,total_capped_wait", ",")}
	counts := map[string][]int{}
	for _, r := range reports {
		sessions = append(sessions, cells(r.sid, r.number, r.policy, r.writes, r.errors, r.unanswered, r.twoSuccesses, r.staleGrant, r.staleBase, r.oldFresh, r.lost, r.review, r.blocked, r.wait, r.stored))
		if counts[r.policy] == nil {
			counts[r.policy] = make([]int, len(summary[0])-1)
			summary = append(summary, []string{r.policy})
		}
		for i, v := range []int{1, r.writes, r.errors, r.unanswered, r.twoSuccesses, r.twoSuccesses * indicator(r.lost != ""), r.oldFresh, indicator(r.staleGrant != ""), len(r.lost), len(r.review), r.blocked, r.wait} {
			counts[r.policy][i] += v
		}
	}
	for i := 1; i < len(summary); i++ {
		for _, v := range counts[summary[i][0]] {
			summary[i] = append(summary[i], strconv.Itoa(v))
		}
	}
	return sessions, summary
}
