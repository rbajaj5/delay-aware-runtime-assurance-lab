package main

import (
	"slices"
	"strconv"
	"sync"
)

// The agent builds its own patch outside the critical section. All policies
// serialize access to the same destination, including the unguarded baseline.
type destination struct {
	mu              sync.Mutex
	epoch, revision int
	accepted        []string
	result          run
}

type snapshot struct {
	epoch, base int
	lines       []string
}

func (d *destination) acquire(who string, tick int) snapshot {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.epoch++
	d.result.Trace = append(d.result.Trace, transition{tick, who, grant + strconv.Itoa(d.epoch), d.revision, nil})
	if who == "B" {
		d.result.Wait = tick - arrival
		d.result.Blocked = false
	}
	return snapshot{d.epoch, d.revision, slices.Clone(d.result.Final)}
}

func (d *destination) publish(who string, tick int, s snapshot) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.result.Policy == "fenced" && (s.epoch != d.epoch || s.base != d.revision) {
		d.result.Review = append(d.result.Review, who)
		d.result.Trace = append(d.result.Trace, transition{tick, who, reject, absent, nil})
		return
	}
	d.revision++
	d.accepted = append(d.accepted, who)
	d.result.Final = s.lines
	d.result.Trace = append(d.result.Trace, transition{tick, who, "published", absent, s.lines})
}

type operation int

const (
	takeClaim operation = iota
	saveFile
)

type task struct {
	tick int
	op   operation
	gate <-chan struct{}
}

// Two persistent writers per session. The clock only dispatches operations;
// it never reads or edits either writer's private copy.
type writers struct {
	a, b        chan task
	ready, done chan struct{}
	wg          sync.WaitGroup
}

func (w *writers) start(d *destination, who string, in <-chan task) {
	var s snapshot
	w.launch(in, func(job task) {
		switch job.op {
		case takeClaim:
			s = d.acquire(who, job.tick)
		case saveFile:
			s.lines = append(s.lines, who)
			d.publish(who, job.tick, s)
		}
	})
}

// The snapshot and key-level experiments share the same persistent workers,
// readiness barrier and completion acknowledgments.
func (w *writers) launch(in <-chan task, execute func(task)) {
	w.wg.Add(1)
	go func() {
		defer w.wg.Done()
		for job := range in {
			if job.gate != nil {
				w.ready <- struct{}{}
				<-job.gate
			}
			execute(job)
			w.done <- struct{}{}
		}
	}()
}

func (w *writers) one(ch chan task, tick int, op operation) {
	ch <- task{tick, op, nil}
	<-w.done
}

// In the free run, do not choose the winner: wait for both workers to be
// ready and release them together. The order is observed in the file log.
func (w *writers) contest(tick int, bOp operation, order string, reverse bool) {
	switch order {
	case "A":
		w.one(w.a, tick, saveFile)
		w.one(w.b, tick, bOp)
	case "B":
		w.one(w.b, tick, bOp)
		w.one(w.a, tick, saveFile)
	case "":
		gate := make(chan struct{})
		dispatch := func(ch chan task, op operation) {
			ch <- task{tick, op, gate}
			<-w.ready
		}
		if reverse {
			dispatch(w.b, bOp)
			dispatch(w.a, saveFile)
		} else {
			dispatch(w.a, saveFile)
			dispatch(w.b, bOp)
		}
		close(gate)
		<-w.done
		<-w.done
	default:
		panic("unknown gate order")
	}
}

func concurrentSession(policy string, finish, lag int, order string, reverse bool) run {
	d := destination{result: run{Policy: policy, Review: []string{}, Lost: []string{}, Final: []string{}, Wait: horizon - arrival, Blocked: true}}
	r := &d.result
	receipt := absent
	if finish != absent {
		r.Finish = ptr(finish)
		if lag != absent {
			receipt = finish + lag
			r.Response = ptr(receipt)
		}
	}
	w := writers{a: make(chan task), b: make(chan task), ready: make(chan struct{}), done: make(chan struct{})}
	w.start(&d, "A", w.a)
	w.start(&d, "B", w.b)
	w.one(w.a, 0, takeClaim)
	// Between dispatches, both workers have acknowledged completion. The
	// clock can append arrival/receipt events without holding the file lock.
	start := absent
	for t := 0; t <= horizon; t++ {
		if t == arrival {
			r.Trace = append(r.Trace, transition{t, "B", "queued", absent, nil})
		}
		expires := policy != "proof_only" && start == absent && t == expiry
		bWrites := start != absent && t == start+service
		switch {
		case t == finish && expires:
			w.contest(t, takeClaim, order, reverse)
			start = t
		case t == finish && bWrites:
			w.contest(t, saveFile, order, reverse)
			bWrites = false
		case t == finish:
			w.one(w.a, t, saveFile)
		}
		confirmed := t == receipt && slices.Contains(d.accepted, "A")
		if t == receipt {
			outcome := "rejected"
			if confirmed {
				outcome = "published"
			}
			r.Trace = append(r.Trace, transition{t, "A", response + outcome, absent, nil})
		}
		if start == absent && t >= arrival && (expires || confirmed) {
			w.one(w.b, t, takeClaim)
			start = t
		}
		if bWrites {
			w.one(w.b, t, saveFile)
		}
	}
	close(w.a)
	close(w.b)
	w.wg.Wait()
	for _, id := range d.accepted {
		if !slices.Contains(r.Final, id) {
			r.Lost = append(r.Lost, id)
		}
	}
	slices.Sort(r.Lost)
	return d.result
}
