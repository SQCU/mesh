# SPDX-License-Identifier: Apache-2.0
"""Static pre-launch KernelLaunchContract for compiled GPU kernels."""

from __future__ import annotations

from .physical_types import DispatchKind, StreamBinding, KernelEffects

from collections.abc import Callable, Mapping
from dataclasses import dataclass


class KernelLaunchContractError(ValueError):
    """Raised statically prior to GPU dispatch when a launch violates KernelLaunchContract."""


@dataclass(frozen=True)
class KernelLaunchContract:
    """Typed static & pre-launch contract attached to compiled GPU kernels."""

    kernel_name: str
    required_block_dim: tuple[int, int, int] | None = None
    min_smem_bytes: int = 0
    smem_bytes_fn: Callable[[Mapping[str, int]], int] | None = None
    min_ptr_align_bytes: int = 16
    divisibility_constraints: tuple[tuple[str, int], ...] = ()
    launch_grid: tuple[int, int, int] | None = None
    arg_schema: tuple[tuple[str, str, str], ...] = ()
    scratch_overrides: tuple[tuple[str, str, int], ...] = ()
    indirect_args_purpose: str = ""
    flat_io_all_outputs: bool = False
    stream_bindings: tuple[StreamBinding | None, ...] = ()
    high_stratum: bool = False
    effects: KernelEffects = KernelEffects()
    dispatch_kind: DispatchKind = DispatchKind.COMPUTE

    def __post_init__(self) -> None:
        if not self.kernel_name:
            raise ValueError("KernelLaunchContract.kernel_name must be non-empty")
        if self.required_block_dim is not None and (
            len(self.required_block_dim) != 3 or any(int(d) <= 0 for d in self.required_block_dim)
        ):
            raise ValueError(f"required_block_dim must be 3 positive ints, got {self.required_block_dim!r}")
        if self.launch_grid is not None and (
            len(self.launch_grid) != 3 or any(int(d) <= 0 for d in self.launch_grid)
        ):
            raise ValueError(f"launch_grid must be 3 positive ints, got {self.launch_grid!r}")
        if int(self.min_smem_bytes) < 0:
            raise ValueError(f"min_smem_bytes must be >= 0, got {self.min_smem_bytes}")
        a = int(self.min_ptr_align_bytes)
        if a < 1 or (a & (a - 1)) != 0:
            raise ValueError(f"min_ptr_align_bytes must be a power of 2 >= 1, got {a}")
        for dim_name, divisor in self.divisibility_constraints:
            if not dim_name or int(divisor) < 1:
                raise ValueError(f"Invalid divisibility constraint ({dim_name!r}, {divisor!r})")

    def required_smem_bytes(self, shape_dims: Mapping[str, int] | None = None) -> int:
        req = int(self.min_smem_bytes)
        if self.smem_bytes_fn is not None and shape_dims is not None:
            req = max(req, int(self.smem_bytes_fn(shape_dims)))
        return req

    def validate_launch(
        self,
        *,
        block_dim: tuple[int, int, int] | None = None,
        smem_bytes: int | None = None,
        ptr_addrs: Mapping[str, int] | None = None,
        shape_dims: Mapping[str, int] | None = None,
    ) -> None:
        """Fail-closed validation before GPU dispatch."""
        if (
            self.required_block_dim is not None
            and block_dim is not None
            and tuple(int(x) for x in block_dim) != self.required_block_dim
        ):
            raise KernelLaunchContractError(
                f"Kernel {self.kernel_name!r} requires block_dim={self.required_block_dim}, got {block_dim}"
            )
        if smem_bytes is not None:
            need = self.required_smem_bytes(shape_dims)
            if int(smem_bytes) < need:
                raise KernelLaunchContractError(
                    f"Kernel {self.kernel_name!r} requires smem_bytes >= {need}, got {smem_bytes}"
                )
        if ptr_addrs is not None and self.min_ptr_align_bytes > 1:
            align = int(self.min_ptr_align_bytes)
            for pname, addr in ptr_addrs.items():
                iaddr = int(addr)
                if iaddr != 0 and (iaddr % align) != 0:
                    raise KernelLaunchContractError(
                        f"Kernel {self.kernel_name!r} pointer {pname!r}=0x{iaddr:x} violates {align}-byte alignment"
                    )
        if shape_dims is not None:
            for dim_name, divisor in self.divisibility_constraints:
                if dim_name in shape_dims and (int(shape_dims[dim_name]) % int(divisor)) != 0:
                    raise KernelLaunchContractError(
                        f"Kernel {self.kernel_name!r} dimension {dim_name}={shape_dims[dim_name]} not divisible by {divisor}"
                    )


__all__ = ["KernelLaunchContract", "KernelLaunchContractError"]
