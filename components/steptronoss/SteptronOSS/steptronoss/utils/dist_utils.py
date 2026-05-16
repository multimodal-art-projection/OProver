import io
import pickle
from dataclasses import is_dataclass
from typing import TypeVar

T = TypeVar("T")

import functools
import operator

import numpy as np
import torch
import torch.distributed
from configurize import DataClass

from steptronoss.core.parallel_state import PM

from .general import list_split_T, recur_to

UNSUPPORTED_DTYPE = -2
dtype_to_id = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
    torch.int64: 3,
    torch.int32: 4,
    torch.int16: 5,
    torch.int8: 6,
    torch.uint8: 7,
    torch.bool: 8,
    None: -1,  # special sentinel for None
}
id_to_dtype = {
    0: torch.float32,
    1: torch.float16,
    2: torch.bfloat16,
    3: torch.int64,
    4: torch.int32,
    5: torch.int16,
    6: torch.int8,
    7: torch.uint8,
    8: torch.bool,
    -1: None,  # None type
}
_dtype_to_id = lambda dtype: dtype_to_id.get(dtype, UNSUPPORTED_DTYPE)  # -2 means unknown
_id_to_dtype = lambda id: id_to_dtype.get(id, UNSUPPORTED_DTYPE)  # -2 means unknown


def object_to_tensor(obj, device):
    f = io.BytesIO()
    pickle.Pickler(f).dump(obj)
    byte_storage = torch.ByteStorage._from_buffer(f.getvalue())  # type: ignore[attr-defined]
    byte_tensor = torch.ByteTensor(byte_storage).to(device)
    local_size = torch.LongTensor([byte_tensor.numel()]).to(device)
    return byte_tensor, local_size


def tensor_to_object(tensor, tensor_size):
    tensor = tensor.cpu()
    buf = tensor.numpy().tobytes()[:tensor_size]
    return pickle.Unpickler(io.BytesIO(buf)).load()


def _get_tensor_info(tensors):
    if isinstance(tensors, type):
        return tensors
    if isinstance(tensors, dict):
        return {k: _get_tensor_info(v) for k, v in tensors.items()}
    elif isinstance(tensors, (list, tuple)):
        return type(tensors)([_get_tensor_info(i) for i in tensors])
    elif isinstance(tensors, DataClass) or is_dataclass(tensors):
        return ("@@dataclass", tensors.__class__, _get_tensor_info(tensors.__dict__))
    elif isinstance(tensors, torch.Tensor):
        return ("@@tensor_info", tensors.shape, tensors.dtype, tensors.is_cuda)
    else:
        return tensors


def _convert_tensor(tensors, rank, src_rank, inp_tensor_obj: T, group, move_to_cuda=False) -> T:
    if isinstance(tensors, dict):
        new_obj = {
            k: _convert_tensor(
                v,
                rank,
                src_rank,
                inp_tensor_obj[k] if rank == src_rank else None,
                group,
                move_to_cuda,
            )
            for k, v in tensors.items()
        }
        if rank == src_rank and not move_to_cuda:
            return inp_tensor_obj
        else:
            return new_obj
    elif isinstance(tensors, tuple) and tensors and tensors[0] == "@@tensor_info":
        _, shape, dtype, is_cuda = tensors
        if rank != src_rank:
            _tensor = torch.empty(shape, dtype=dtype, device=torch.cuda.current_device())
        else:
            # _tensor = inp_tensor_obj.to(torch.cuda.current_device(), non_blocking=True)
            _tensor = inp_tensor_obj.to(torch.cuda.current_device(), non_blocking=True).contiguous()
        torch.distributed.broadcast(_tensor, src=src_rank, group=group)
        if not is_cuda and not move_to_cuda:
            _tensor = _tensor.to("cpu")
        return _tensor
    elif isinstance(tensors, tuple) and tensors and tensors[0] == "@@dataclass":
        new_obj = tensors[1](
            **_convert_tensor(
                tensors[2],
                rank,
                src_rank,
                inp_tensor_obj.__dict__ if rank == src_rank else None,
                group,
                move_to_cuda,
            )
        )
        if rank == src_rank and not move_to_cuda:
            return inp_tensor_obj
        else:
            return new_obj
    elif isinstance(tensors, (list, tuple)):
        new_obj = type(tensors)([
            _convert_tensor(
                value,
                rank,
                src_rank,
                inp_tensor_obj[idx] if rank == src_rank else None,
                group,
                move_to_cuda,
            )
            for idx, value in enumerate(tensors)
        ])
        if rank == src_rank and not move_to_cuda:
            return inp_tensor_obj
        else:
            return new_obj
    else:
        return tensors


def broadcast_tensors(inp_tensor_obj: T, src_rank, group, move_to_cuda=False, direct=False) -> T:
    """This function work just like broadcast_object_list, with acceleration for tensors
    and won't cause device mismatch.
    from huhp: This function broadcast any object and accelerate Tensor broadcast
    Fix by zhy: objects on src_rank are never recreated.
    """
    # transfer tensor meta info
    rank = torch.distributed.get_rank()
    if direct:
        tensor_info = [inp_tensor_obj]
        torch.distributed.broadcast_object_list(tensor_info, src=src_rank, group=group)
        inp_tensor_obj = tensor_info[0]
        return inp_tensor_obj
    if rank == src_rank:
        info = _get_tensor_info(inp_tensor_obj)
        tensor_info = [info]
    else:
        tensor_info = [None]

    torch.distributed.broadcast_object_list(tensor_info, src=src_rank, group=group)
    tensor_info = tensor_info[0]

    ret_tensor_dict = _convert_tensor(tensor_info, rank, src_rank, inp_tensor_obj, group, move_to_cuda)

    return ret_tensor_dict


def all_to_all_tensors(tensors: list[torch.Tensor], group, dtype, device, async_op=False):
    group_size = torch.distributed.get_world_size(group)
    group_rank = torch.distributed.get_rank(group)
    assert len(tensors) == group_size
    tensor_info = [t.shape for t in tensors]
    all_tensor_infos = [None] * group_size
    torch.distributed.all_gather_object(all_tensor_infos, tensor_info, group=group)
    recv_tensors = []
    for info in all_tensor_infos:
        shape = info[group_rank]
        recv_tensors.append(torch.empty(shape, dtype=dtype, device=device))
    handle = torch.distributed.all_to_all(recv_tensors, tensors, group=group, async_op=async_op)
    if async_op:
        return handle, recv_tensors
    return recv_tensors


def all_to_all_objects(objects: list, group=None):

    device = "cuda"
    group_size = torch.distributed.get_world_size(group)
    group_rank = torch.distributed.get_rank(group)
    assert len(objects) == group_size
    tensor_info, datas = [], []
    for obj in objects:
        data = object_to_tensor(obj, device)[0]
        tensor_info.append(data.numel())
        datas.append(data)
    all_tensor_infos = [None] * group_size
    torch.distributed.all_gather_object(all_tensor_infos, tensor_info, group=group)
    recv_tensors = []
    for info in all_tensor_infos:
        shape = info[group_rank]
        recv_tensors.append(torch.empty(shape, dtype=torch.uint8, device=device))

    torch.distributed.all_to_all(recv_tensors, datas, group=group)

    objects = [tensor_to_object(data, len(data)) for data in recv_tensors]

    return objects


def dict_to_tensor(obj: dict[str, torch.Tensor], comm_device: torch.device) -> torch.Tensor:
    """
    Packs a dict of torch.Tensors into a single torch.uint8 tensor to optimize memory usage.
    The resulting tensor contains all metadata (keys, original dtype, original shape, original device) and the actual tensor data.
    The final tensor is constructed directly on the comm_device.

    Layout:
    +----------------------------------------------+
    |   Single torch.uint8 Tensor (on comm_device) |
    +----------------------------------------------+
    | +------------------------------------------+ |
    | |         Header (16 bytes, uint8)         | |
    | |------------------------------------------| |
    | | len_pickled_meta (uint64, 8 bytes)       | |
    | |------------------------------------------| |
    | | len_all_data_bytes (uint64, 8 bytes)     | |
    | +------------------------------------------| |
    | +------------------------------------------| |
    | |  Pickled Overall Metadata (uint8)        | |
    | |  (length = value of len_pickled_meta)    | |
    | |------------------------------------------| |
    | | bytes( pickle.dumps([                    | |
    | | (key1, dtype_id1, shape1_list, dev_str1),| |
    | | ...                                      | |
    | | (keyN, dtype_idN, shapeN_list, dev_strN) | |
    | | ]) )                                     | |
    | +------------------------------------------+ |
    | +------------------------------------------+ |
    | |  Concatenated Data Bytes (uint8)         | |
    | |  (length = value of len_all_data_bytes)  | |
    | |------------------------------------------| |
    | | Tensor1_as_bytes (uint8)                 | |
    | | ...                                      | |
    | | TensorN_as_bytes (uint8)                 | |
    | +------------------------------------------+ |
    +----------------------------------------------+

    Args:
        obj: Dict to be packed, with string keys and torch.Tensor values. Tensors may be on CPU or GPU.
        comm_device: The communication device where the final packed uint8 tensor resides (typically GPU).

    Returns:
        A flattened torch.uint8 tensor (on comm_device) containing all information.
    """
    overall_metadata_list = []
    data_uint8_views_on_comm_device = []  # store uint8 data views/copies already on comm_device

    # 1. Process each tensor: collect metadata, prepare its uint8 representation on comm_device
    for key, tensor_val in obj.items():
        if not isinstance(tensor_val, torch.Tensor):
            raise TypeError(
                f"All values in the dictionary must be torch.Tensor. Found type {type(tensor_val)} for key '{key}'"
            )

        original_device_str = str(tensor_val.device)
        if original_device_str != "cpu":
            original_device_str = "cuda"  # ignore GPU index, e.g. "cuda:0" -> "cuda"
        original_dtype_id = _dtype_to_id(tensor_val.dtype)
        if original_dtype_id == UNSUPPORTED_DTYPE:
            raise ValueError(f"Unsupported dtype {tensor_val.dtype} for key '{key}'")

        original_shape_list = list(tensor_val.shape)

        overall_metadata_list.append((key, original_dtype_id, original_shape_list, original_device_str))

        # Ensure tensor is contiguous for reliable view operations
        tensor_contig = tensor_val.contiguous()

        # Get flattened uint8 view
        # view() is shallow copy, does not change data location. flatten() is also shallow copy.
        uint8_view_on_source_device = tensor_contig.view(torch.uint8).flatten()

        if uint8_view_on_source_device.device == comm_device:
            data_uint8_views_on_comm_device.append(uint8_view_on_source_device)
        else:
            # If not on comm_device, copy its uint8 view to comm_device
            # non_blocking=True can provide a performance advantage on hardware with a separate copy queue
            data_uint8_views_on_comm_device.append(uint8_view_on_source_device.to(comm_device, non_blocking=True))

        # Release references to the original tensor_val and tensor_contig if they are large and no longer needed
        del tensor_val
        del tensor_contig

    # 2. Serialize metadata (done on CPU, result is small, then copied to comm_device)
    pickled_metadata_bytes = pickle.dumps(overall_metadata_list)
    # torch.frombuffer creates a CPU tensor
    pickled_metadata_tensor_cpu = torch.frombuffer(pickled_metadata_bytes, dtype=torch.uint8)
    pickled_metadata_on_comm_device = pickled_metadata_tensor_cpu.to(comm_device, non_blocking=True)
    del pickled_metadata_tensor_cpu  # release CPU copy

    # 3. Create header (done on CPU, result is small, then copied to comm_device)
    len_meta_bytes = len(pickled_metadata_on_comm_device)
    len_data_bytes = sum(t.numel() for t in data_uint8_views_on_comm_device)

    header_tensor_int64_cpu = torch.tensor([len_meta_bytes, len_data_bytes], dtype=torch.int64, device="cpu")
    # .numpy().tobytes() is the standard way to get underlying bytes
    header_uint8_tensor_cpu = torch.frombuffer(header_tensor_int64_cpu.numpy().tobytes(), dtype=torch.uint8)
    header_on_comm_device = header_uint8_tensor_cpu.to(comm_device, non_blocking=True)
    del header_tensor_int64_cpu, header_uint8_tensor_cpu  # release CPU copies

    # 4. Concatenate all parts on comm_device
    # Note: torch.cat takes a list of tensors
    all_parts = [
        header_on_comm_device,
        pickled_metadata_on_comm_device,
    ] + data_uint8_views_on_comm_device
    final_packed_tensor = torch.cat(all_parts)

    # Consider cleaning up intermediate lists and tensors to help memory management (Python GC handles it)
    del overall_metadata_list, data_uint8_views_on_comm_device
    del pickled_metadata_on_comm_device, header_on_comm_device, all_parts
    # For very large operations, torch.cuda.empty_cache() can be called manually, but be careful as it blocks.
    # if comm_device.type == 'cuda':
    #     torch.cuda.synchronize(comm_device) # ensure all copies are finished
    #     torch.cuda.empty_cache()

    return final_packed_tensor


def tensor_to_dict(flat_byte_tensor_on_comm_device: torch.Tensor, keep_on_comm_device: bool = False) -> dict:
    """
    Unpacks a single torch.uint8 tensor (packed by dict_to_tensor) back to the original dict, optimizing memory usage.
    The flat tensor is on comm_device (typically GPU). If keep_on_comm_device=True, restored tensors stay on the comm_device; otherwise they are restored to CPU or GPU per their original device string.

    Args:
        flat_byte_tensor_on_comm_device: The torch.uint8 tensor generated by dict_to_tensor, located on the comm_device.
        keep_on_comm_device: Whether to keep restored tensors on the comm_device, reducing memory footprint.

    Returns:
        A dict with the same structure and contents as the original dict before packing.
    """
    comm_device = flat_byte_tensor_on_comm_device.device
    # 1. Parse header (copy small header chunk from comm_device to CPU for parsing)
    header_on_comm_device = flat_byte_tensor_on_comm_device[:16]
    header_cpu = header_on_comm_device.cpu()  # small data, low copy cost
    # .numpy().tobytes() is safer because the returned numpy array is writable, which frombuffer requires
    header_numpy_int64 = np.frombuffer(header_cpu.numpy().tobytes(), dtype=np.int64)
    len_pickled_meta = int(header_numpy_int64[0])
    # len_all_data_bytes = int(header_numpy_int64[1]) # can be used for validation or direct slicing
    del header_on_comm_device, header_cpu  # release small tensors

    # 2. Extract and deserialize metadata (copy small metadata chunk from comm_device to CPU for unpickling)
    meta_start_idx = 16
    meta_end_idx = meta_start_idx + len_pickled_meta
    pickled_metadata_on_comm_device = flat_byte_tensor_on_comm_device[meta_start_idx:meta_end_idx]
    # .numpy().tobytes() is also for frombuffer
    pickled_metadata_bytes_cpu = pickled_metadata_on_comm_device.cpu().numpy().tobytes()
    overall_metadata_list = pickle.loads(pickled_metadata_bytes_cpu)
    del pickled_metadata_on_comm_device, pickled_metadata_bytes_cpu  # release small tensors

    # 3. Starting index of data block on comm_device
    data_block_start_idx = meta_end_idx

    reconstructed_dict = {}
    current_data_offset_in_data_block = 0

    # 4. Rebuild tensors one by one
    for key, dtype_id, shape, original_device_str in overall_metadata_list:
        original_dtype = _id_to_dtype(dtype_id)
        if original_dtype == UNSUPPORTED_DTYPE:  # not found in _id_to_dtype
            raise ValueError(f"Unknown dtype_id {dtype_id} for key '{key}' during deserialization.")

        target_device = comm_device if keep_on_comm_device else torch.device(original_device_str)

        # Calculate byte size for current tensor
        num_elements = np.prod(shape) if shape else 1  # scalar shape=[] prod=1
        num_bytes_for_current_tensor = 0
        if num_elements > 0:
            # Use a temporary CPU scalar to safely get element_size
            _temp_scalar_cpu = torch.empty((), dtype=original_dtype, device="cpu")
            element_size = _temp_scalar_cpu.element_size()
            del _temp_scalar_cpu
            # Compatibility for cases where element_size may be 0 for certain PyTorch versions or special dtypes
            if element_size == 0 and original_dtype != torch.bool:
                try:
                    element_size = torch.tensor([], dtype=original_dtype).itemsize
                except RuntimeError:
                    raise ValueError(f"Could not determine element size for dtype {original_dtype}")
            num_bytes_for_current_tensor = num_elements * element_size

        # Get uint8 view of current tensor bytes from the flat tensor on comm_device (still on comm_device)
        # This is a view operation, very lightweight
        current_tensor_bytes_on_comm_device_view = flat_byte_tensor_on_comm_device[
            data_block_start_idx + current_data_offset_in_data_block : data_block_start_idx
            + current_data_offset_in_data_block
            + num_bytes_for_current_tensor
        ]

        # Decide how to reconstruct based on target_device
        current_reconstruction_shape = shape if shape else ()  # torch.empty needs () for scalars

        if num_bytes_for_current_tensor == 0:  # Handle 0-byte tensors (e.g. shape=[0, N] or specific empty scalars)
            reconstructed_tensor = torch.empty(current_reconstruction_shape, dtype=original_dtype, device=target_device)
        else:
            # Create the final empty tensor directly on the target device
            reconstructed_tensor = torch.empty(current_reconstruction_shape, dtype=original_dtype, device=target_device)

            if reconstructed_tensor.numel() > 0:  # Only copy if target tensor has elements
                # Get uint8 view of the target tensor storage
                target_uint8_view = reconstructed_tensor.view(torch.uint8).view(-1)

                # Copy source byte data (on comm_device) to target uint8 view
                # If target_device differs from comm_device, .to(target_device) performs one data copy
                # Otherwise it is an intra-device copy
                # :target_uint8_view.numel() ensures only the required bytes are copied
                source_bytes_for_copy = current_tensor_bytes_on_comm_device_view.to(target_device, non_blocking=True)
                # cuda -> cpu is not safe according to https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html#other-copy-directions-gpu-cpu-cpu-mps
                if target_device == torch.device("cpu"):
                    torch.cuda.synchronize()
                target_uint8_view.copy_(source_bytes_for_copy[: target_uint8_view.numel()])
                del source_bytes_for_copy  # if copy occurred, release this intermediate copy

        reconstructed_dict[key] = reconstructed_tensor
        current_data_offset_in_data_block += num_bytes_for_current_tensor
        del current_tensor_bytes_on_comm_device_view  # release view

    # Consider cleaning up references to the input large tensors
    del flat_byte_tensor_on_comm_device
    # if torch.cuda.is_available(): # if CUDA is used
    #     torch.cuda.empty_cache() # use with caution

    return reconstructed_dict


def all_to_all_dicts(objs: list[dict[str, torch.Tensor]], group, device):
    comm_dtype = torch.uint8  # `dtype` from arg is ignored
    obj_tensors = [dict_to_tensor(obj, comm_device=device) for obj in objs]
    recv_tensors = all_to_all_tensors(obj_tensors, group=group, dtype=comm_dtype, device=device)
    objs = [tensor_to_dict(tensor, keep_on_comm_device=True) for tensor in recv_tensors]
    return objs


def redistributed_tp(
    splited_state_dict: list[dict[str, torch.Tensor]],
    dtype,
    device,
    dp_group=None,
) -> dict[str, torch.Tensor]:
    # ranks:
    # input:
    # 0 [[A ], [A1], [], []]
    # 1 [[B ], [B1], [], []]
    # 2 [[], [], [C ], [C1]]
    # 3 [[], [], [D ], [D1]]
    # output:
    # 0 [[A ], [B ], [], []]
    # 1 [[A1], [B1], [], []]
    # 2 [[], [], [C ], [D ]]
    # 3 [[], [], [C1], [D1]]
    group = None  # in world
    world_size = torch.distributed.get_world_size(group)

    tgt_tp_size = len(splited_state_dict)
    tgt_dp_size = world_size // tgt_tp_size

    if dp_group is None:
        src_dp_size = PM.size_of("DP")
        my_dp_rank = PM.rank_in("DP")
    else:
        src_dp_size = torch.distributed.get_world_size(dp_group)
        my_dp_rank = torch.distributed.get_rank(dp_group)

    if tgt_dp_size >= src_dp_size:
        repeat_times = tgt_dp_size // src_dp_size

        repeated_state_dicts = []  # len = world_size
        # world = 5, tgt_dp=4, src_dp=2, make last empty
        # src_dp=0: [[data], [data], [    ], [    ], [    ]]
        # src_dp=1: [[    ], [    ], [data], [data], [    ]]
        # NOTE: The inference parallel hierarchy follows a nested
        # structure: DP -> PP -> TP
        for i in range(tgt_dp_size):
            start = my_dp_rank * repeat_times
            end = (my_dp_rank + 1) * repeat_times
            if my_dp_rank == (src_dp_size - 1):
                end = tgt_dp_size
            if start <= i < end:
                repeated_state_dicts.extend(splited_state_dict)
            else:
                repeated_state_dicts.extend([{}] * tgt_tp_size)
    else:  # tgt_dp_size < src_dp_size
        # Shrinking DP: multiple source DP ranks map to the same target DP rank.
        # Since DP replicas should have identical weights, we pick a single "leader"
        # source DP rank for each target DP rank to avoid redundant sends.
        #
        repeated_state_dicts = []  # len = world_size

        # Map this source DP rank to a target DP bucket:
        my_target_dp = (my_dp_rank * tgt_dp_size) // src_dp_size
        # The leader is the first source rank that falls into this bucket:
        leader_for_bucket = (my_target_dp * src_dp_size) // tgt_dp_size
        is_leader = my_dp_rank == leader_for_bucket

        for i in range(tgt_dp_size):
            if i == my_target_dp and is_leader:
                repeated_state_dicts.extend(splited_state_dict)
            else:
                repeated_state_dicts.extend([{}] * tgt_tp_size)

    repeated_state_dicts += [{}] * (world_size - len(repeated_state_dicts))

    # repeated_state_dicts = splited_state_dict * tgt_dp_size
    all_rank_dicts = all_to_all_dicts(repeated_state_dicts, group, device=device)  # len = world
    output = {}
    for data in all_rank_dicts:
        output.update(data)
    return output


def all_gather_object(object, group=None):
    output = [None] * torch.distributed.get_world_size(group)
    torch.distributed.all_gather_object(output, object, group=group)
    return output


def _get_comm_device(device):
    if device is None:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")
    if isinstance(device, str):
        return torch.device(device)
    return device


def _all_gather_sizes(size_tensor: torch.Tensor, group=None) -> list[int]:
    world_size = torch.distributed.get_world_size(group)
    size_list = [torch.empty_like(size_tensor) for _ in range(world_size)]
    torch.distributed.all_gather(size_list, size_tensor, group=group)
    return [int(s.item()) for s in size_list]


def all_gather_dict(
    obj: dict[str, torch.Tensor],
    group=None,
    device=None,
    keep_on_comm_device: bool = False,
):
    comm_device = _get_comm_device(device)
    packed = dict_to_tensor(obj, comm_device=comm_device)
    size_tensor = torch.tensor([packed.numel()], dtype=torch.int64, device=comm_device)
    sizes = _all_gather_sizes(size_tensor, group=group)
    max_size = max(sizes) if sizes else 0
    if packed.numel() < max_size:
        pad = torch.empty(max_size - packed.numel(), device=comm_device, dtype=packed.dtype)
        packed = torch.cat([packed, pad], dim=0)
    recv_tensors = [
        torch.empty(max_size, device=comm_device, dtype=packed.dtype)
        for _ in range(torch.distributed.get_world_size(group))
    ]
    torch.distributed.all_gather(recv_tensors, packed, group=group)
    return [
        tensor_to_dict(
            recv_tensors[i][: sizes[i]],
            keep_on_comm_device=keep_on_comm_device,
        )
        for i in range(len(recv_tensors))
    ]


def gather_dict(
    obj: dict[str, torch.Tensor],
    group=None,
    dst: int = 0,
    device=None,
    keep_on_comm_device: bool = False,
):
    comm_device = _get_comm_device(device)
    packed = dict_to_tensor(obj, comm_device=comm_device)
    size_tensor = torch.tensor([packed.numel()], dtype=torch.int64, device=comm_device)
    sizes = _all_gather_sizes(size_tensor, group=group)
    max_size = max(sizes) if sizes else 0
    if packed.numel() < max_size:
        pad = torch.empty(max_size - packed.numel(), device=comm_device, dtype=packed.dtype)
        packed = torch.cat([packed, pad], dim=0)
    global_rank = torch.distributed.get_rank()
    dst_global = torch.distributed.get_global_rank(group, dst)
    gather_list = None
    if global_rank == dst_global:
        gather_list = [
            torch.empty(max_size, device=comm_device, dtype=packed.dtype)
            for _ in range(torch.distributed.get_world_size(group))
        ]
    torch.distributed.gather(packed, gather_list=gather_list, dst=dst_global, group=group)
    if global_rank != dst_global:
        return None
    return [
        tensor_to_dict(
            gather_list[i][: sizes[i]],
            keep_on_comm_device=keep_on_comm_device,
        )
        for i in range(len(gather_list))
    ]


def concat_list_in_group(local_list: list, group=None):
    """Basically, this function should act just like:

    **sum(all_gather_object(local_list, group=group), list())**

    but optimized peak mem when data available only on single rank.
    """
    local_size = len(local_list)
    world_sizes = all_gather_object(local_size)
    have_data = [s > 0 for s in world_sizes]

    if sum(have_data) == 1:
        # broadcast
        src = have_data.index(True)
        return broadcast_tensors(local_list, src_rank=src, group=group)
    else:
        return functools.reduce(operator.iadd, all_gather_object(local_list, group=group), [])


def gather_object(objects, group=None, dst=0):
    send = [list()] * torch.distributed.get_world_size(group)
    send[dst] = objects
    resv = all_to_all_objects(send, group=group)
    return resv


def list_balance(data: list, group=None) -> tuple[list, tuple]:
    """This function re-org data to each rank of the group.
    Rank 0: [0, 1, 2, 3, 4] -> [0, 1, 2]
    Rank 1: [5]                [3, 4, 5]
    returns: balanced_data, restore_info
    """
    rank = torch.distributed.get_rank(group)
    world_size = torch.distributed.get_world_size(group)
    all_data_len: list[int] = all_gather_object(len(data), group=group)

    data_ids: torch.Tensor = torch.arange(sum(all_data_len))
    actual_ids = data_ids.split(all_data_len)
    balanced_ids = list_split_T(data_ids, len(all_data_len))

    send = [[data[k] for k, j in enumerate(actual_ids[rank]) if j in balanced_ids[i]] for i in range(world_size)]
    send = recur_to(send, "cpu")
    balanced_data = functools.reduce(operator.iadd, all_to_all_objects(send, group=group), [])
    return balanced_data, (actual_ids, balanced_ids, group)


def list_unbalance(balanced_data: list, restore_info: tuple) -> list:
    """This is the inverse function of list_balance, restore data to original ranks.
    Rank 0: [0, 1, 2] -> [0, 1, 2, 3, 4]
    Rank 1: [3, 4, 5]    [5]
    """

    actual_ids, balanced_ids, group = restore_info
    rank = torch.distributed.get_rank(group)
    world_size = torch.distributed.get_world_size(group)

    send = [
        [balanced_data[k] for k, j in enumerate(balanced_ids[rank]) if j in actual_ids[i]] for i in range(world_size)
    ]
    send = recur_to(send, "cpu")
    restored_data = functools.reduce(operator.iadd, all_to_all_objects(send, group=group), [])
    return restored_data


def balanced_map(func, data: list, group=None) -> list:
    """like Map, but balance data in group"""
    balanced_data, restore_info = list_balance(data=data, group=group)

    balanced_outs = [func(d) for d in balanced_data]

    output = list_unbalance(balanced_outs, restore_info)
    return output


def send_obj(object, dst, group):
    tensor, size = object_to_tensor(object, device="cuda")
    torch.distributed.send(size, dst=dst, group=group)
    return torch.distributed.isend(tensor, dst=dst, group=group)


def isend_obj(object, dst, group):
    tensor, size = object_to_tensor(object, device="cuda")
    handles = []
    handles.append(torch.distributed.isend(size, dst=dst, group=group))
    handles.append(torch.distributed.isend(tensor, dst=dst, group=group))
    return handles


def wait_all(handles):
    for handle in handles:
        handle.wait()


def recv_obj(src, group):
    size = torch.LongTensor([0]).to("cuda")
    torch.distributed.recv(size, src=src, group=group)
    tensor = torch.empty([size.item()], dtype=torch.int8, device="cuda")
    torch.distributed.recv(tensor, src=src, group=group)
    object = tensor_to_object(tensor, size)
    return recur_to(object, "cuda")


def pack_tensors(tensors_dict: dict, names: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack tensors of different dtypes into a bytes tensor

    Args:
        tensors_dict: Dict containing various tensors
        names: List of tensor names, use default order if None

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - shapes_and_dtypes: [num_tensors, 3], each row is [shape1, shape2, dtype_id]
            - packed_data: packed bytes tensor
    """

    shapes_and_dtypes = []
    data_chunks = []

    # Uniformly handle int-type fields, convert to tensors
    for key, value in tensors_dict.items():
        if value is None:
            continue
        if not torch.is_tensor(value):
            assert isinstance(value, int), f"The value of key {key} must be int, but got {type(value)}:{value}"
            tensors_dict[key] = torch.tensor([value], dtype=torch.int64, device="cuda")

    for name in names:
        tensor = tensors_dict.get(name)
        if tensor is None:
            shapes_and_dtypes.append([-1, -1, -1])
            continue

        # Record shape and dtype
        shape = list(tensor.shape)
        if len(shape) == 1:
            shape = [shape[0], 1]  # 1D tensor becomes 2D
        elif len(shape) == 0:
            shape = [1, 1]  # scalar becomes 2D
        elif len(shape) > 2:
            raise ValueError(f"Unsupported tensor shape: {shape}, name: {name}")
        tensor_info = shape + [_dtype_to_id(tensor.dtype)]  # [shape1, shape2, dtype_id]
        shapes_and_dtypes.append(tensor_info)

        # Convert directly to bytes tensor
        nbytes = tensor.numel() * tensor.element_size()
        data_chunks.append(tensor.contiguous().clone().cuda().view(torch.uint8).reshape(nbytes))  # ensure on GPU

    # Pack shapes and dtypes info
    shapes_and_dtypes = torch.tensor(shapes_and_dtypes, dtype=torch.int64, device="cuda")

    # Pack data as bytes tensor
    packed_data = torch.cat(data_chunks) if data_chunks else torch.empty(0, dtype=torch.uint8, device="cuda")
    return shapes_and_dtypes, packed_data


def unpack_tensors(shapes_and_dtypes: torch.Tensor, packed_data: torch.Tensor, names: list[str]) -> dict:
    """Unpack tensors of different dtypes from bytes tensor

    Args:
        shapes_and_dtypes: [num_tensors, 3], each row is [numel, shape..., dtype]
        packed_data: packed bytes tensor
        names: List of tensor names, use default order if None

    Returns:
        dict: unpacked tensor dict
    """

    tensors_dict = {}
    offset = 0

    for i, name in enumerate(names):
        tensor_info = shapes_and_dtypes[i]

        # Handle None values
        if tensor_info[0] == -1:
            tensors_dict[name] = None
            continue

        # Parse shape and dtype
        shape = tensor_info[:-1].tolist()  # [shape1, shape2]
        if shape[1] == 1 and name != "input":  # keep input as 2D
            shape = [shape[0]]  # restore to 1D
        dtype = _id_to_dtype(tensor_info[-1].item())
        if dtype == -2:  # unknown dtype ID
            raise ValueError(f"Unknown dtype id: {tensor_info[-1].item()}")

        # Calculate byte size
        numel = np.prod(shape)
        nbytes = numel * dtype.itemsize

        if nbytes == 0:
            # Handle empty tensor case
            tensor = torch.empty(shape, dtype=dtype, device="cuda")
        else:
            # Extract and convert back to tensor from packed_data
            tensor_bytes = packed_data[offset : offset + nbytes]
            tensor = torch.empty(numel, dtype=dtype, device="cuda")
            tensor_view = tensor.view(torch.uint8)
            tensor_view.copy_(tensor_bytes[: tensor_view.numel()])
            tensor = tensor.view(shape)

        tensors_dict[name] = tensor
        offset += nbytes

    return tensors_dict


def recv_tensors(names: list[str], src: int, group=None) -> dict:
    """Receive multiple tensors of different data types"""
    # Update shapes_and_dtypes size to accommodate prefill_num
    shapes_and_dtypes = torch.empty([len(names), 3], dtype=torch.int64, device="cuda")
    # 1. Receive shapes and dtypes info
    handle = torch.distributed.irecv(shapes_and_dtypes, src, group=group)
    handle.wait()
    # 2. Calculate total size of packed_data
    total_bytes = sum(
        np.prod(info[:-1].tolist()) * _id_to_dtype(info[-1].item()).itemsize
        for info in shapes_and_dtypes
        if info[0] != -1  # skip None values
    )

    # 3. Receive packed data
    packed_data = torch.empty(total_bytes, dtype=torch.uint8, device="cuda")
    handle = torch.distributed.irecv(packed_data, src, group=group)
    handle.wait()

    # 4. Unpack tensors
    tensors_dict = unpack_tensors(shapes_and_dtypes, packed_data, names)
    return tensors_dict


def send_tensors(tensors_dict: dict, dst: int, group=None) -> list[torch.distributed.Work]:
    """Asynchronously send multiple tensors of different data types"""
    # Ensure all int-type data is converted to tensors
    names = list(tensors_dict.keys())

    # 1. Pack tensors
    shapes_and_dtypes, packed_data = pack_tensors(tensors_dict, names=names)

    # 2. Send shapes and dtypes info
    handles = [torch.distributed.isend(shapes_and_dtypes, dst, group=group)]

    # 3. Send packed data
    handles.append(torch.distributed.isend(packed_data, dst, group=group))
    return handles
