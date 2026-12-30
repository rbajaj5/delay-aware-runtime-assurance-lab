// A discrete event clock keeps the outcome independent of goroutine scheduling.
package main

import (
	"encoding/json"
	"slices"
	"strconv"
)

const (
	expiry   = 5
	horizon  = 12
	arrival  = 1
	service  = 2
	absent   = -1
	grant    = "granted epoch "
	response = "epoch 1 response: "
	reject   = "rejected; preserve patch for review"
)

var policies = []string{"timeout", "proof_only", "fenced"}

type transition struct {
	tick        int
	actor, kind string
	base        int
	lines       []string
}

// Match the compact trace tuples of the original simulator.
func (e transition) MarshalJSON() ([]byte, error) {
	row := []any{e.tick, e.actor, e.kind}
	if e.base != absent {
		row = append(row, e.base)
	}
	if e.lines != nil {
		row = append(row, e.lines)
	}
	return json.Marshal(row)
}

type run struct {
	Policy   string       `json:"policy"`
	Finish   *int         `json:"a_write_attempt_tick"`
	Response *int         `json:"a_response_tick"`
	Wait     int          `json:"b_wait_ticks"`
	Blocked  bool         `json:"b_blocked"`
	Review   []string     `json:"review"`
	Lost     []string     `json:"accepted_but_overwritten"`
	Final    []string     `json:"final_lines"`
	Trace    []transition `json:"trace"`
}

type totals struct {
	Count   int `json:"schedules"`
	Lost    int `json:"lost_accepted_edits"`
	Blocked int `json:"blocked_at_horizon"`
	Review  int `json:"rejected_for_review"`
	Wait    int `json:"total_b_wait_ticks_capped"`
}

type experiment struct {
	Scope   string            `json:"scope"`
	Expiry  int               `json:"expiry"`
	Horizon int               `json:"horizon"`
	Arrival int               `json:"b_arrival"`
	Service int               `json:"b_service"`
	Summary map[string]totals `json:"summary"`
	Runs    []run             `json:"runs"`
}

func indicator(ok bool) int {
	if ok {
		return 1
	}
	return 0
}

func simulate(policy string, finish, delay int) run {
	r := run{Policy: policy, Review: []string{}, Lost: []string{}, Final: []string{}, Wait: horizon - arrival, Blocked: true}
	receipt, start := absent, absent
	if finish != absent {
		r.Finish = &finish
		if delay != absent {
			receipt = finish + delay
			r.Response = &receipt
		}
	}
	epoch, rev := 0, 0
	type claim struct {
		epoch, base int
		snapshot    []string
	}
	pending := map[string]claim{}
	accepted := []string{}
	issue := func(t int, who string) {
		epoch++
		pending[who] = claim{epoch, rev, append(slices.Clone(r.Final), who)}
		r.Trace = append(r.Trace, transition{t, who, grant + strconv.Itoa(epoch), rev, nil})
	}
	write := func(t int, who string) {
		c := pending[who]
		if policy == "fenced" && (c.epoch != epoch || c.base != rev) {
			r.Review = append(r.Review, who)
			r.Trace = append(r.Trace, transition{t, who, reject, absent, nil})
			return
		}
		r.Final = c.snapshot
		rev++
		accepted = append(accepted, who)
		r.Trace = append(r.Trace, transition{t, who, "published", absent, r.Final})
	}
	issue(0, "A")
	for t := 0; t <= horizon; t++ {
		if t == arrival {
			r.Trace = append(r.Trace, transition{t, "B", "queued", absent, nil})
		}
		// At equal timestamps commit A, deliver A's receipt, then grant B.
		if t == finish {
			write(t, "A")
		}
		confirmed := t == receipt && slices.Contains(accepted, "A")
		if t == receipt {
			result := "rejected"
			if confirmed {
				result = "published"
			}
			r.Trace = append(r.Trace, transition{t, "A", response + result, absent, nil})
		}
		if t >= arrival && r.Blocked && (confirmed || (policy != "proof_only" && t == expiry)) {
			start, r.Blocked, r.Wait = t, false, t-arrival
			issue(t, "B")
		}
		if !r.Blocked && t == start+service {
			write(t, "B")
		}
	}
	for _, id := range accepted {
		if !slices.Contains(r.Final, id) {
			r.Lost = append(r.Lost, id)
		}
	}
	slices.Sort(r.Lost)
	return r
}

func simulateAll() experiment {
	e := experiment{Scope: "Synthetic stress cases, not measured workloads or failure rates.",
		Expiry: expiry, Horizon: horizon, Arrival: arrival, Service: service, Summary: map[string]totals{}}
	for _, finish := range []int{2, 4, 6, 8, absent} {
		for _, lag := range []int{0, 4, absent} {
			if finish == absent && lag != absent {
				continue
			}
			for _, policy := range policies {
				r := simulate(policy, finish, lag)
				e.Runs = append(e.Runs, r)
				s := e.Summary[policy]
				s.Count++
				s.Lost += len(r.Lost)
				s.Review += len(r.Review)
				s.Blocked += indicator(r.Blocked)
				s.Wait += r.Wait
				e.Summary[policy] = s
			}
		}
	}
	return e
}
