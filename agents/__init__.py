"""Agent registries.

Agents are organized by learning paradigm:

- ``offline_agents``: offline RL agents under ``agents/offline``.
- ``online_agents``: online RL agents under ``agents/online`` (to be added).

``agents`` is kept as a backward-compatible alias for ``offline_agents``.
New code should use ``offline_agents`` / ``online_agents`` explicitly.
"""

import importlib
from collections.abc import Mapping


_OFFLINE_AGENT_SPECS = {
    'dfp': ('agents.offline.dfp', 'DFPAgent'),
    'diffusion_ql': ('agents.offline.diffusion_ql', 'DiffusionQLAgent'),
    'driftql': ('agents.offline.driftql', 'DriftQLAgent'),
    'fql': ('agents.offline.fql', 'FQLAgent'),
    'idql': ('agents.offline.idql', 'IDQLAgent'),
    'ifql': ('agents.offline.ifql', 'IFQLAgent'),
    'iql': ('agents.offline.iql', 'IQLAgent'),
    'qgdp': ('agents.offline.qgdp', 'QGDPAgent'),
    'rebrac': ('agents.offline.rebrac', 'ReBRACAgent'),
    'sac': ('agents.offline.sac', 'SACAgent'),
}

_ONLINE_AGENT_SPECS = {
    'qgdp': ('agents.online.qgdp', 'QGDPAgent'),
    'wqgdp': ('agents.online.wqgdp', 'WQGDPAgent'),
}


class AgentRegistry(Mapping):
    """Mapping from agent name to class, loaded on first use."""

    def __init__(self, specs):
        self._specs = specs
        self._cache = {}

    def __getitem__(self, name):
        if name not in self._specs:
            raise KeyError(name)
        if name not in self._cache:
            module_name, class_name = self._specs[name]
            module = importlib.import_module(module_name)
            self._cache[name] = getattr(module, class_name)
        return self._cache[name]

    def __iter__(self):
        return iter(self._specs)

    def __len__(self):
        return len(self._specs)


offline_agents = AgentRegistry(_OFFLINE_AGENT_SPECS)
online_agents = AgentRegistry(_ONLINE_AGENT_SPECS)

# Backward-compatible alias for code that still does ``agents[name]``.
agents = offline_agents
