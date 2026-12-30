"""The first outage seed illustrates mechanism; the paired batch measures effects."""

CUES = [
    (
        "intro",
        0,
        "Two personal agents got permission to write. | The trouble is, they got the same workspace at the same time.",
    ),
    (
        "intro",
        1,
        "Imagine forty eight people, each with their own assistant. | No swarm, no group chat. Just four shared workspaces.",
    ),
    (
        "trace",
        0,
        "Here's one synthetic replay. Agent twelve starts a sync at tick six. | Agent thirty three is waiting to run a build.",
    ),
    (
        "trace",
        1,
        "At tick nine, routine status reports disappear. | The four tick timer expires a tick later.",
    ),
    (
        "trace",
        2,
        "Both requests look successful in the agent traces. | The workspace audit shows three ticks of overlap.",
    ),
    (
        "trace",
        3,
        "A platform admin needs that shared view. | A granted request is not the same thing as a finished job.",
    ),
    (
        "fit",
        0,
        "Could we check who actually finished? | During the outage, we can afford one live check per tick.",
    ),
    (
        "fit",
        1,
        "We start with seven hundred and sixty eight timed tool calls | recorded in the agent trajectory interchange format.",
    ),
    (
        "fit",
        2,
        "The tensor has three axes. Job type, last confirmed busy age, | and time since the grant. We hide some cells before fitting.",
    ),
    (
        "fit",
        3,
        "The model estimates which jobs have finished. | That score buys a place in line for a check, not permission to write.",
    ),
    (
        "board",
        10,
        "Back at tick ten, the model picks workspace B. | The live check confirms it's free. Agent five gets in.",
    ),
    (
        "board",
        13,
        "At tick thirteen, workspace D is confirmed free. | Now thirty three can start without overlapping twelve.",
    ),
    (
        "board",
        15,
        "Two ticks later, D ranks first again. | This time the check says busy. The next agent has to wait.",
    ),
    (
        "board",
        16,
        "One tick later, the check comes back clear. | The guard lets agent two start.",
    ),
    (
        "trace",
        4,
        "The same two requests still succeed. | Only the second start time changed. The overlap is gone.",
    ),
    (
        "sample",
        0,
        "In this replay, both ways of choosing checks finish forty three jobs. | One example can't tell us which scheduler does better.",
    ),
    (
        "results",
        0,
        "We ran five hundred and twelve matched outage schedules on a GPU. | Count finished jobs by tick forty eight, not just grants.",
    ),
    (
        "results",
        1,
        "Timeouts finish almost forty three jobs on average. | But every schedule has at least one conflicting grant.",
    ),
    (
        "results",
        2,
        "Letting a prediction clear the lock on its own | still causes violations in twenty five schedules.",
    ),
    (
        "results",
        3,
        "Waiting for routine confirmation avoids those violations. | It also leaves more than fourteen jobs unfinished, on average.",
    ),
    (
        "fair",
        0,
        "For a fairer test, give four policies fifteen live checks each. | None grants an occupied workspace in this experiment.",
    ),
    (
        "fair",
        1,
        "Tensor ranking finishes point seven three more jobs than oldest first. | Against a masked lookup table, the gain is just point one two.",
    ),
    (
        "fair",
        2,
        "Give that table all the calibration cells, and it wins by a little. | A simpler method can work just as well with good records.",
    ),
    (
        "shift",
        0,
        "Now switch which job types run long, without retraining. | The tensor loses nearly two jobs to oldest first.",
    ),
    (
        "shift",
        1,
        "Take away the live checks, and the protected gain disappears. | A prediction can't substitute for a missing receipt.",
    ),
    (
        "end",
        0,
        "For the builder, measure finished work and the cost of waiting. | For the admin, check the grant against the actual owner.",
    ),
    (
        "end",
        1,
        "Let inference choose where to look. | Let current evidence decide who gets to write.",
    ),
]
