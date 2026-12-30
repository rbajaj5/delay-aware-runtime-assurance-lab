// Package dispatch defines the limits for a small request queue.
package dispatch

// Attempts includes the first attempt.
func Attempts() int {
	return 2
}

// TimeoutMS is the budget for one attempt.
func TimeoutMS() int {
	return 30
}

// Workers is the size of the pool.
func Workers() int {
	return 4
}

// Capacity is the maximum number of outstanding jobs.
func Capacity() int {
	return 16
}

// CanStart is called before enqueuing a job.
func CanStart(depth int) bool {
	return depth < Capacity()
}
