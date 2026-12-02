"""CQL(H) regularizer from CHAI section 4.1, approximating action sum by proposals."""
import torch


def cql_regularizer(online_proposals: torch.Tensor, online_data: torch.Tensor):
    """log sum_a exp Q(s,a) - Q(s, a_data).

    The sum over all actions is approximated with the sampled proposals PLUS the
    logged dataset action, as in the original CQL(H) objective, where the sum runs
    over every action including the one in the data. Including it keeps the
    regularizer >= 0 and stops it from pushing the logged action's Q upward forever.
    """
    all_q = torch.cat([online_proposals.reshape(-1), online_data.reshape(1)])
    return torch.logsumexp(all_q, dim=0) - online_data

def cql_loss(bellman_mse, proposal_qs, logged_q, alpha):
    """Bellman error plus alpha x the CQL penalty, which pushes down Q on unseen actions."""
    return bellman_mse + alpha * cql_regularizer(proposal_qs, logged_q)
