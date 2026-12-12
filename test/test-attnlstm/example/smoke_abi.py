"""Windows x64 ABI v2 regression. Pass the path to the built DLL."""
import ctypes as ct
from pathlib import Path
import sys


def run(path):
    dll = ct.CDLL(str(Path(path).resolve()))
    u32, i32, u64, f32 = ct.c_uint32, ct.c_int32, ct.c_uint64, ct.c_float
    handle, P, ref = ct.c_void_p, ct.POINTER, ct.byref

    class Input(ct.Structure):
        _fields_ = [('observe', f32 * 128), ('inner', f32 * 8)]

    class Ctrl(ct.Structure):
        _fields_ = [('reward', f32), ('command', u32), ('net_index', i32), ('seed', u64)]

    class Output(ct.Structure):
        _fields_ = [('act', f32 * 2)]

    class InputLease(ct.Structure):
        _fields_ = [('token', u64), ('inputs', P(Input)), ('controls', P(Ctrl)),
                    ('count', u32), ('block_id', i32)]

    class OutputLease(ct.Structure):
        _fields_ = [('token', u64), ('data', P(Output)), ('count', u32), ('block_id', i32)]

    class Opt(ct.Structure):
        _fields_ = [(name, f32) for name in ('lr', 'beta', 'weight_decay', 'clip_norm')]

    class Params(ct.Structure):
        _fields_ = ([('seed', u64)] + [(name, f32) for name in ('sigma0', 'sigma_min', 'decay', 'gamma', 'lambda_')]
                    + [('actor', Opt), ('critic', Opt), ('mutation_probability', f32), ('mutation_stddev', f32)])

    class Info(ct.Structure):
        _fields_ = ([(name, u32) for name in ('abi_version', 'info_size', 'input_size', 'ctrl_size', 'output_size',
                    'optimizer_size', 'params_size', 'stats_size', 'ticket_size', 'obs_n', 'obs_dim', 'inner_dim',
                    'act_dim', 'a2c_steps', 'actor_lag', 'chunk_size', 'io_buffers')]
                    + [('runtime', i32), ('driver', i32), ('devices', i32), ('input_lease_size', u32), ('output_lease_size', u32), ('implementation_version', u32)])

    class Stats(ct.Structure):
        _fields_ = [('critic', u64), ('actor', u64), ('age', u32), ('status', u32)]

    def bind(name, *args, ret=i32):
        fn = getattr(dll, 'attnlstm_' + name)
        fn.argtypes, fn.restype = args, ret
        return fn

    errmsg = bind('last_error', ret=ct.c_char_p)
    def expect(actual, wanted=0):
        if actual != wanted:
            raise RuntimeError(f'{actual} != {wanted}: {errmsg()!r}')

    expect(bind('abi_version', ret=u32)(), 2)
    query, defaults = bind('query_info', P(Info), u32), bind('default_params', P(Params))
    info, params = Info(), Params()
    for invalid_size in (Info.implementation_version.offset, ct.sizeof(info)-1, ct.sizeof(info)+1):
        expect(query(ref(info), invalid_size), 1)  # reject incomplete and oversized records
    expect(query(ref(info), ct.sizeof(info)))
    expect(info.abi_version, 2)
    expect(info.implementation_version, 0x000300)
    for name, wire in (('info', Info), ('input', Input), ('ctrl', Ctrl), ('output', Output), ('optimizer', Opt),
                       ('params', Params), ('stats', Stats), ('ticket', u64), ('input_lease', InputLease),
                       ('output_lease', OutputLease)):
        expect(getattr(info, name + '_size'), ct.sizeof(wire))
    expect(defaults(ref(params)))
    create, destroy = bind('create', i32, P(Params), P(handle)), bind('destroy', handle)
    begin, end = bind('begin_step', handle), bind('end_step', handle)
    cancel = bind('cancel_step', handle)
    acquire = bind('acquire_input', handle, i32, P(InputLease))
    abandon = bind('abandon_input', handle, u64)
    submit = bind('submit_input', handle, u64, P(u64))
    output = bind('acquire_output', handle, u64, P(OutputLease))
    release = bind('release_output', handle, u64)
    stats = bind('net_stats', handle, i32, P(Stats))
    h, other, ticket, state = handle(), handle(), u64(), Stats()
    i, o = InputLease(), OutputLease()
    params.gamma = 2
    expect(create(1, ref(params), ref(h)), 1)
    if h.value is not None:
        raise RuntimeError('failed create returned a handle')
    expect(defaults(ref(params))); expect(create(1, ref(params), ref(h)))
    try:
        expect(create(1, None, ref(other)))
        try:
            expect(stats(h, 0, ref(state))); expect(state.status, 2)  # DEAD until initialized
            expect(begin(h)); expect(acquire(h, 0, ref(i))); expect(i.count, 1); expect(i.block_id, 0)
            expect(abandon(other, i.token), 1); expect(abandon(h, i.token)); expect(abandon(h, i.token), 1)
            expect(acquire(h, 0, ref(i)))
            i.inputs[0] = Input()
            i.controls[0] = Ctrl(0, 99, -1, 42)
            expect(submit(h, i.token, ref(ticket)), 1)  # repair still-live lease
            i.controls[0].command = 1
            expect(submit(h, i.token, ref(ticket))); expect(abandon(h, i.token), 1)
            expect(output(other, ticket, ref(o)), 1); expect(output(h, ticket, ref(o)))
            expect(o.count, 1); expect(o.block_id, 0)
            if not all(-1 <= a <= 1 for a in o.data[0].act):
                raise RuntimeError('invalid action in direct output view')
            expect(release(other, o.token), 1); expect(end(h), 2); expect(release(h, o.token))
            expect(release(h, o.token), 1); expect(output(h, ticket, ref(o)), 1); expect(end(h))
            expect(stats(h, 0, ref(state))); expect(state.status, 1)
            expect(begin(h)); expect(acquire(h, 0, ref(i))); expect(cancel(h)); expect(abandon(h, i.token), 1)
            expect(begin(h)); expect(acquire(h, 0, ref(i))); i.controls[0] = Ctrl()
            expect(submit(h, i.token, ref(ticket))); expect(cancel(h)); expect(output(h, ticket, ref(o)), 1)
            expect(begin(h)); expect(acquire(h, 0, ref(i))); i.controls[0] = Ctrl()
            expect(submit(h, i.token, ref(ticket))); expect(output(h, 0, ref(o))); expect(cancel(h))
            expect(release(h, o.token), 1)
        finally:
            expect(destroy(other))
    finally:
        expect(destroy(h))
    print('ctypes ABI v2 passed: direct leases, initialize, validation retry, stale/foreign tokens, cancel')


if __name__ == '__main__':
    run(sys.argv[1])
