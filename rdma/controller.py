"""One complete-function controller for placement and engine shares.

It never selects a measured winner or turns a failed function into a synthetic timing. The immutable proposal is the
evidence identity; a caller must not change its operands inside a function. Routes are the bridges' own, per page, and
are never a decision here.
"""
import copy
from whole import FunctionFlow


class WholeFunctionController:
    VERSION = 'whole-function-controller-v2'

    def __init__(self, decisions, workload, schedule=None, calibrate=True, history_limit=64, **options):
        if not decisions:
            raise ValueError('a function controller needs declared decisions')
        self.workload = copy.deepcopy(workload)
        self.schedule = copy.deepcopy(schedule)
        self.flow = FunctionFlow(decisions, **options)
        self.history_limit = max(4, int(history_limit))
        self.failures = []
        self._rank_records = []
        self._proposal = self.flow.ask(explore=not calibrate)

    def proposal(self, explore=None):
        if explore is False:
            return copy.deepcopy(self.flow.ask(explore=False))
        return copy.deepcopy(self._proposal)

    ask = proposal

    @property
    def parts(self):
        return self.proposal()['parts']

    @property
    def round(self):
        return self.flow.round

    @property
    def history(self):
        return self.flow.history

    def observe(self, observation):
        expected = self._proposal
        if (observation.get('id') != expected['id'] or observation.get('parts') != expected['parts']
                or observation.get('workload') != self.workload):
            raise ValueError('whole-call evidence must name the exact realized proposal and workload')
        record = {**observation, 'phase': expected['phase']}
        self._proposal = self.flow.observe(record)
        self.flow.history[:] = self.flow.history[-self.history_limit:]
        if observation.get('complete') and ('rank_seconds' in observation or 'rank_points' in observation):
            self._rank_records.append({
                'complete': True,
                'parts': copy.deepcopy(observation.get('parts')),
                'rank_seconds': copy.deepcopy(observation.get('rank_seconds')),
                'rank_points': observation.get('rank_points'),
            })
            self._rank_records[:] = self._rank_records[-self.history_limit:]
        return self.proposal()

    def completed(self, seconds, proposal=None, **evidence):
        """Submit one actually completed whole invocation."""
        proposal = self.proposal() if proposal is None else proposal
        return self.observe({**evidence, 'id': proposal['id'], 'parts': proposal['parts'],
                             'scope': 'function', 'complete': True,
                             'workload': self.workload, 'seconds': seconds})

    def rebalance_cluster(
        self,
        cluster,
        codec_per_node,
        *,
        bytes_per_unit,
        m,
        n_total,
        k,
        rank_ids=None,
        grain=64,
        total_resident_bytes=0.0,
    ):
        """Between calls, feed completed per-rank observations into ``rebalance_cluster_from_observations``.

        Never mutates an in-flight proposal; only consumes completed whole-call evidence
        from ``self.history`` (explicit ``rank_seconds`` / ``rank_points`` or per-rank
        ``parts`` paired with ``seconds``) to return ``(calibrated_cluster, shares, units)``.
        """
        from mesh_compiler.hardware_model import rebalance_cluster_from_observations

        ids = tuple(cluster.node_ids if rank_ids is None else rank_ids)
        obs = {nid: [] for nid in ids}
        decision_key = next(iter(self.flow.decisions.keys()), None)
        for rec in (*getattr(self, '_rank_records', ()), *self.history):
            if not rec.get('complete', False):
                continue
            rpts = rec.get('rank_points')
            if isinstance(rpts, dict):
                for nid, pts in rpts.items():
                    if nid in obs:
                        obs[nid] = pts
                continue
            rsec = rec.get('rank_seconds')
            parts = rec.get('parts') or {}
            if isinstance(rsec, dict):
                vec = parts.get(decision_key) if (decision_key is not None and isinstance(parts.get(decision_key), (list, tuple))) else None
                for idx, nid in enumerate(ids):
                    t_s = rsec.get(nid, rsec.get(str(nid), 0.0))
                    u = vec[idx] if (vec is not None and idx < len(vec)) else parts.get(nid, parts.get(str(nid), 0))
                    if isinstance(obs[nid], list) and u > 0 and t_s > 0:
                        obs[nid].append((u, t_s))
        measured = {nid: v for nid, v in obs.items() if v}
        return rebalance_cluster_from_observations(
            cluster,
            measured,
            codec_per_node,
            bytes_per_unit=bytes_per_unit,
            m=m,
            n_total=n_total,
            k=k,
            subgroup=ids,
            grain=grain,
            total_resident_bytes=total_resident_bytes,
        )

    def failed(self, reason, proposal=None):
        """Record a structural/runtime failure. No rollback and no invented cost."""
        proposal = self.proposal() if proposal is None else proposal
        self.failures.append({'proposal': copy.deepcopy(proposal), 'reason': str(reason)})
        self.failures[:] = self.failures[-self.history_limit:]
        return self.proposal()

    def state(self):
        return {'version': self.VERSION, 'workload': copy.deepcopy(self.workload),
                'schedule': copy.deepcopy(self.schedule), 'history_limit': self.history_limit,
                'flow': self.flow.state(), 'proposal': self.proposal(), 'failures': copy.deepcopy(self.failures)}

    @classmethod
    def of(cls, state):
        if state.get('version') != cls.VERSION:
            raise ValueError('unsupported whole-function controller state')
        obj = cls.__new__(cls)
        obj.workload, obj.schedule = copy.deepcopy(state['workload']), copy.deepcopy(state.get('schedule'))
        obj.history_limit = int(state.get('history_limit', 64))
        obj.flow = FunctionFlow.of(state['flow'])
        obj._proposal, obj.failures = copy.deepcopy(state['proposal']), copy.deepcopy(state.get('failures', []))
        obj._rank_records = []
        return obj
