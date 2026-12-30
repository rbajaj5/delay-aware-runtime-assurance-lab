package dispatch

// Label maps a customer to the name of a queue.
func Label(customer string) string {
	return customer
}

// Route selects the queue for an incoming request.
func Route(customer string) string {
	return Label(customer)
}
