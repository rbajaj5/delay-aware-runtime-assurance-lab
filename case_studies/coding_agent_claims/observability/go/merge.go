package main

import (
	"maps"
	"sync"
)

// A small settings language: absent, false and true are three different states.
// Neither text diffs nor arbitrary source edits are accepted by this model.
type settingsFile map[string]bool

type editCase struct {
	Name      string       `json:"name"`
	Base      settingsFile `json:"base"`
	A         settingsFile `json:"proposed_a"`
	B         settingsFile `json:"proposed_b"`
	Exclusive bool         `json:"exclusive"`
}

var editCases = []editCase{
	{"disjoint", settingsFile{}, settingsFile{"CACHE": true}, settingsFile{"RETRY": true}, false},
	{"identical", settingsFile{}, settingsFile{"CACHE": true}, settingsFile{"CACHE": true}, false},
	{"opposite", settingsFile{}, settingsFile{"CACHE": true}, settingsFile{"CACHE": false}, false},
	{"delete_edit", settingsFile{"CACHE": false}, settingsFile{}, settingsFile{"CACHE": true}, false},
	{"exclusive", settingsFile{}, settingsFile{"FAST": true}, settingsFile{"SAFE": true}, true},
}

func sameValue(x, y settingsFile, key string) bool {
	a, inX := x[key]
	b, inY := y[key]
	return inX == inY && a == b
}

// Apply the old writer's intent to the current file, never its whole snapshot.
// Reject the whole patch on *any* conflict, including a failed postcondition.
func reconcile(base, proposal, current settingsFile, exclusive bool) (settingsFile, string) {
	candidate := maps.Clone(current)
	keys := maps.Clone(base)
	maps.Copy(keys, proposal)
	for k := range keys {
		if sameValue(base, proposal, k) || sameValue(proposal, current, k) {
			continue
		}
		if !sameValue(base, current, k) {
			return current, "key_conflict"
		}
		if v, ok := proposal[k]; ok {
			candidate[k] = v
		} else {
			delete(candidate, k)
		}
	}
	if exclusive && candidate["FAST"] && candidate["SAFE"] {
		return current, "rule_conflict"
	}
	if maps.Equal(candidate, current) {
		return current, "already_applied"
	}
	return candidate, "merged"
}

type fileClaim struct {
	epoch, revision int
	base            settingsFile
}
type submission struct {
	claim    fileClaim
	proposed settingsFile
}
type mergeEvent struct {
	Who      string       `json:"worker"`
	Kind     string       `json:"operation"`
	Revision int          `json:"revision"`
	Stored   settingsFile `json:"stored"`
}

type fileStore struct {
	mu              sync.Mutex
	epoch, revision int
	current         settingsFile
	pending         *submission
	log             []mergeEvent
	exclusive       bool
}

func (f *fileStore) record(who, kind string) {
	f.log = append(f.log, mergeEvent{who, kind, f.revision, maps.Clone(f.current)})
}

func (f *fileStore) acquire(who string) fileClaim {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.epoch++
	f.record(who, "claim")
	return fileClaim{f.epoch, f.revision, maps.Clone(f.current)}
}

// Both arms reject the expired writer and retain its patch. No late writer
// can merge directly. The successful owner gets the new revision for a CAS.
func (f *fileStore) save(who string, s submission) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	if s.claim.epoch != f.epoch || s.claim.revision != f.revision {
		if f.pending != nil {
			panic("profile permits one pending patch")
		}
		f.pending = &s
		f.record(who, "staged")
		return absent
	}
	f.current = maps.Clone(s.proposed)
	f.revision++
	f.record(who, "committed")
	return f.revision
}

func (f *fileStore) resolve(owner fileClaim, expectedRevision int) string {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.pending == nil {
		return "no_patch"
	}
	if owner.epoch != f.epoch || expectedRevision != f.revision {
		f.record("B", "stale_owner_or_revision")
		return "stale_owner_or_revision"
	}
	s := f.pending
	candidate, status := reconcile(s.claim.base, s.proposed, f.current, f.exclusive)
	switch status {
	case "merged":
		f.current = candidate
		f.revision++
		f.pending = nil
	case "already_applied":
		f.pending = nil
	}
	f.record("B", status)
	return status
}

const resolvePatch operation = saveFile + 1

type mergeTrace struct {
	Events  []mergeEvent `json:"events"`
	Pending bool         `json:"pending_review"`
}

// Specialize the existing publish test: A owns r0 at 0, B arrives at 1,
// takes over at 5. Both submit at 7. A separate owner action follows the
// two acknowledgments; its CPU or queue service time is not modeled.
func mergeSession(c editCase, automatic bool, order string, reverse bool) mergeTrace {
	store := fileStore{current: maps.Clone(c.Base), exclusive: c.Exclusive}
	w := writers{a: make(chan task), b: make(chan task), ready: make(chan struct{}), done: make(chan struct{})}
	start := func(who string, ch chan task, proposed settingsFile) {
		var claim fileClaim
		revision := absent
		w.launch(ch, func(job task) {
			switch job.op {
			case takeClaim:
				claim = store.acquire(who)
			case saveFile:
				revision = store.save(who, submission{claim, maps.Clone(proposed)})
			case resolvePatch:
				store.resolve(claim, revision)
			}
		})
	}
	start("A", w.a, c.A)
	start("B", w.b, c.B)
	w.one(w.a, 0, takeClaim)
	w.one(w.b, expiry, takeClaim)
	w.contest(expiry+service, saveFile, order, reverse)
	if automatic {
		w.one(w.b, expiry+service, resolvePatch)
	}
	close(w.a)
	close(w.b)
	w.wg.Wait()
	return mergeTrace{store.log, store.pending != nil}
}
