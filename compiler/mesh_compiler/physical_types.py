"""Physical scheduling and storage identities shared by planners and target emitters."""
from dataclasses import dataclass
from enum import StrEnum


class MappingKind(StrEnum):
    UNIFORM = "uniform"
    HARDWARE_PROBE = "hardware_probe"
    BLOCK_CYCLE = "block_cycle"
    EXPLICIT_AFFINITY = "explicit_affinity"
    CONTIGUOUS = "contiguous"


class MemoryModel(StrEnum):
    UNIFIED_ZERO_COPY = "unified_zero_copy"
    DISCRETE_DMA = "discrete_dma"


class DomainBindingRecipe(StrEnum):
    NONE = "none"
    AGX_CLUSTER_GROUP_INDEX = "agx_cluster_group_index"


class DomainSplitMode(StrEnum):
    NONE = "none"
    ROW_LOCAL = "row_local"
    TILE_REPLICATED = "tile_replicated"


class EngineKind(StrEnum):
    GPU = "gpu"
    ANE = "ane"
    SME2 = "sme2"
    PYTHON = "python"
    DMA_NHI = "dma_nhi"
    DMA_IPC = "dma_ipc"


class AxisKind(StrEnum):
    ROW = "row"
    COL = "col"
    TWO_D = "2d"
    RAGGED = "ragged"
    AUTO = "auto"


class DispatchKind(StrEnum):
    COMPUTE = "compute"
    COLLECTIVE = "collective"
    EMBEDDED_TRAVERSAL = "embedded_traversal"
    FRAME_CAST = "frame_cast"


class BufferOwnership(StrEnum):
    PROGRAM = "program"
    WAVE = "wave"


class BufferRole(StrEnum):
    STAGING = "staging"
    USER_EDGE = "user_edge"
    PARAM = "param"
    PAGE_TABLE = "page_table"
    SCRATCH = "scratch"
    WEIGHT_PACKED = "weight_packed"
    PUBLISH = "publish"
    PEER_IPC = "peer_ipc"
    PEER_TX = "peer_tx"
    PEER_FLAG = "peer_flag"
    PEER_RX = "peer_rx"
    LOCAL_FLAG = "local_flag"
    AUX_IN = "aux_in"
    AUX_OUT = "aux_out"
    AUX_PTX = "aux_ptx"
    AUX_PRX = "aux_prx"
    NIC_IN = "nic_in"
    NIC_OUT = "nic_out"
    NIC_RX_IN = "nic_rx_in"
    NIC_RX_OUT = "nic_rx_out"
    SELF_SHARD_IN = "self_shard_in"
    SELF_SHARD_OUT = "self_shard_out"
    MONOID_IN = "monoid_in"
    MONOID_OUT = "monoid_out"
    TEMPORARY = "temporary"
    SLAB = "slab"


class MemorySpace(StrEnum):
    REG = "reg"
    SMEM = "sram"
    HBM = "hbm"
    UNIFIED = "unified"
    DEVICE = "device"
    SHARED = "shared"
    HOST = "host"


@dataclass(frozen=True, slots=True)
class BufferRef:
    owner: BufferOwnership
    program: str
    symbol: str
    role: BufferRole
    space: MemorySpace = MemorySpace.DEVICE
    stream: str | None = None


class OperandSide(StrEnum):
    A = "a"
    W = "w"


class TransformSide(StrEnum):
    IN = "in"
    OUT = "out"
    BOTH = "both"


class PanelLayout(StrEnum):
    SOURCE = "source"
    ORDERED = "ordered"


class RopeLayout(StrEnum):
    NEOX = "neox"
    INTERLEAVED = "interleaved"


class KernelKind(StrEnum):
    TC_FA = "tc_fa"
    TC_SPLITKV_FA_S1 = "tc_splitkv_fa_s1"
    TC_DUAL_VIEW_FA = "tc_dual_view_fa"
    TC_PAGED_FA = "tc_paged_fa"


@dataclass(frozen=True, slots=True)
class StreamBinding:
    side: OperandSide
    stream: str
    block_shape: tuple[int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class KernelEffects:
    workgroup_barrier: bool = False
    cooperative_store: bool = False
    strict_ieee: bool = False


class MegaBindingRole(StrEnum):
    CONTROL = "ctrl"
    POINTER_TABLE = "ptr_tab"
    RING_IN = "ring_in"
    RING_OUT = "ring_out"
    MIRROR = "l2_mirror"
    REPLICA = "dom_rep"


@dataclass(frozen=True, slots=True)
class MegaBinding:
    role: MegaBindingRole
    slot: int
    symbol: str = ""


class BufferPurpose(StrEnum):
    SPLITK_PARTIAL = "splitk_partial"
    C2_CHUNK_A = "c2_chunk_a"
    C2_CHUNK_B = "c2_chunk_b"
    SPLITKV_PARTIAL = "splitkv_partial"
    SPLITKV_LSE = "splitkv_lse"
    GATE_UP_SCRATCH = "gate_up_scratch"
    FA4_LSE = "fa4_lse"
    SPARSE_TILE_TASKS = "sparse_tile_tasks"
    SPARSE_INDIRECT_ARGS = "sparse_indirect_args"
    SPARSE_X_PERM = "sparse_x_perm"
    SPARSE_SA_PERM = "sparse_sa_perm"
