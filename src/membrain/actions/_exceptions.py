class ActionNotFoundError(Exception):
    pass


class ActionAlreadyExecutedError(Exception):
    pass


class ActionNotPendingError(Exception):
    pass


class DecisionNotFoundError(Exception):
    pass


class DecisionNotApprovedError(Exception):
    pass


class DependencyBeliefNotActiveError(Exception):
    pass


class BeliefNotFoundError(Exception):
    pass


class ActionExecutionTransactionError(Exception):
    pass
