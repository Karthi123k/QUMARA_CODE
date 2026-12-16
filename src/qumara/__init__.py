"""QuMARA: An Intent-Aware Multi-Agent Authentication Orchestration Framework
for Quantum-Safe Cloud-Native Microservices (Revision 3.1).
"""
from .policy import POLICIES, LABELS, MECH, CATEGORY, PolicyRepository, compute_security_floor
from .intent import W_EVAL, INTENT_NAMES, IntentEngine
from .telemetry import AGENTS, OBS_DIMS, GLOBAL_DIM, CRITIC_STATE_DIM, compute_telemetry_features, build_specialized_observations
from .reward import compute_aqs_components, evaluation_aqs, intent_aqs, shaped_intent_reward, intent_satisfaction
from .orchestrator import intent_weighted_plurality_vote, project_security_floor, DynamicHysteresis, QuMARAController
from .gateway import PQCVerifier, generate_pqc_keypair, issue_pqc_jwt
from .env import CalibModel, QuMARADecPOMDPEnv, make_workload_schedule
from .marl import Actor, HYPERPARAMETERS, load_trained_checkpoint

__version__ = "3.1.0"

__all__ = [
    "__version__",
    "POLICIES",
    "LABELS",
    "MECH",
    "CATEGORY",
    "PolicyRepository",
    "compute_security_floor",
    "W_EVAL",
    "INTENT_NAMES",
    "IntentEngine",
    "AGENTS",
    "OBS_DIMS",
    "GLOBAL_DIM",
    "CRITIC_STATE_DIM",
    "compute_telemetry_features",
    "build_specialized_observations",
    "compute_aqs_components",
    "evaluation_aqs",
    "intent_aqs",
    "shaped_intent_reward",
    "intent_satisfaction",
    "intent_weighted_plurality_vote",
    "project_security_floor",
    "DynamicHysteresis",
    "QuMARAController",
    "PQCVerifier",
    "generate_pqc_keypair",
    "issue_pqc_jwt",
    "CalibModel",
    "QuMARADecPOMDPEnv",
    "make_workload_schedule",
    "Actor",
    "HYPERPARAMETERS",
    "load_trained_checkpoint",
]
