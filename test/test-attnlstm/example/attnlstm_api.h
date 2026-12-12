#ifndef ATTNLSTM_API_H
#define ATTNLSTM_API_H
#include <stdint.h>
#define ATTNLSTM_OBS_N 16u
#define ATTNLSTM_OBS_DIM 8u
#define ATTNLSTM_INNER_DIM 8u
#define ATTNLSTM_ACT_DIM 2u
/* Natural x64 alignment. These are the actual leased objects, not copies of
   private C++ structures. Fill every valid record on every acquisition. */
/* Entity-major observations: a zero final feature masks that entity; any
   nonzero final feature is retained as input. The slot count stays fixed. */
typedef struct attnlstm_input { float observe[ATTNLSTM_OBS_N*ATTNLSTM_OBS_DIM], inner[ATTNLSTM_INNER_DIM]; } attnlstm_input;
typedef struct attnlstm_ctrl { float reward; uint32_t command; int32_t net_index; uint64_t seed; } attnlstm_ctrl;
/* Executed actions: each component is a Gaussian draw clipped to [-1, 1]. */
typedef struct attnlstm_output { float act[ATTNLSTM_ACT_DIM]; } attnlstm_output;
#ifdef _WIN32
# ifdef ATTNLSTM_BUILD_DLL
#  define ATTNLSTM_API __declspec(dllexport)
# else
#  define ATTNLSTM_API __declspec(dllimport)
# endif
# define ATTNLSTM_CALL __cdecl
#else
# define ATTNLSTM_API
# define ATTNLSTM_CALL
#endif
#ifdef __cplusplus
extern "C" {
#endif
#define ATTNLSTM_ABI_VERSION 2u
enum { ATTNLSTM_OK=0, ATTNLSTM_INVALID_ARGUMENT=1, ATTNLSTM_INVALID_STATE=2,
       ATTNLSTM_CUDA_ERROR=3, ATTNLSTM_OUT_OF_MEMORY=4, ATTNLSTM_INTERNAL_ERROR=5,
       ATTNLSTM_NEED_COLLECT=6 };
enum { ATTNLSTM_NONE=0, ATTNLSTM_INITIALIZE=1, ATTNLSTM_DISCARD=2 };
enum { ATTNLSTM_NEW=0, ATTNLSTM_ACTIVE=1, ATTNLSTM_DEAD=2 };
typedef struct attnlstm_handle attnlstm_handle;
typedef uint64_t attnlstm_ticket;
typedef struct attnlstm_input_lease {
    uint64_t token; attnlstm_input* inputs; attnlstm_ctrl* controls; uint32_t count; int32_t block_id;
} attnlstm_input_lease;
typedef struct attnlstm_output_lease {
    uint64_t token; const attnlstm_output* data; uint32_t count; int32_t block_id;
} attnlstm_output_lease;
typedef struct attnlstm_optimizer { float lr, beta, weight_decay, clip_norm; } attnlstm_optimizer;
typedef struct attnlstm_params {
    uint64_t seed; float sigma0, sigma_min, decay, gamma, lambda_;
    attnlstm_optimizer actor, critic; float mutation_probability, mutation_stddev;
} attnlstm_params;
typedef struct attnlstm_stats { uint64_t critic_updates, actor_updates; uint32_t age, status; } attnlstm_stats;
typedef struct attnlstm_info {
    uint32_t abi_version, info_size, input_size, ctrl_size, output_size, optimizer_size, params_size, stats_size, ticket_size;
    uint32_t obs_n, obs_dim, inner_dim, act_dim, a2c_steps, actor_lag, chunk_size, io_buffers;
    int32_t cuda_runtime_version, cuda_driver_version, cuda_device_count;
    uint32_t input_lease_size, output_lease_size;
    uint32_t implementation_version; /* 0xMMmmpp; independent of abi_version. */
} attnlstm_info;
#define ATTNLSTM_FN(type) ATTNLSTM_API type ATTNLSTM_CALL
ATTNLSTM_FN(uint32_t) attnlstm_abi_version(void);
/* Thread-local diagnostic for the most recent failed call. Copy before next call or DLL unload. */
ATTNLSTM_FN(const char*) attnlstm_last_error(void);
/* ABI v2 requires the complete record including implementation_version. Pass sizeof(*out). */
ATTNLSTM_FN(int32_t) attnlstm_query_info(attnlstm_info* out, uint32_t out_bytes);
ATTNLSTM_FN(int32_t) attnlstm_default_params(attnlstm_params* out);
/* Start all networks DEAD; pass NULL for default parameters. Use this handle on one CPU thread
   and its original current CUDA device. A CUDA failure on a handle makes it destroy-only.
   Destroy consumes the handle and all outstanding views/tickets even on error. */
ATTNLSTM_FN(int32_t) attnlstm_create(int32_t networks, const attnlstm_params* params, attnlstm_handle** out);
ATTNLSTM_FN(int32_t) attnlstm_destroy(attnlstm_handle* h);
ATTNLSTM_FN(int32_t) attnlstm_begin_step(attnlstm_handle* h);
/* block_id is the zero-based block index, not a network index. The last block may be short.
   Fill all count input and ctrl records in place. On NEED_COLLECT consume/release an older result
   before retrying. Do not use pointers after successful submit/abandon, cancel or destroy. */
ATTNLSTM_FN(int32_t) attnlstm_acquire_input(attnlstm_handle* h, int32_t block_id, attnlstm_input_lease* out);
ATTNLSTM_FN(int32_t) attnlstm_submit_input(attnlstm_handle* h, uint64_t token, attnlstm_ticket* out);
ATTNLSTM_FN(int32_t) attnlstm_abandon_input(attnlstm_handle* h, uint64_t token);
/* A nonzero ticket requests a specific result; zero selects any available result (may wait).
   NEED_COLLECT means an earlier result in this lane must be released first. Successful acquire
   consumes the ticket. Output is read-only until release, cancel or destroy. */
ATTNLSTM_FN(int32_t) attnlstm_acquire_output(attnlstm_handle* h, attnlstm_ticket ticket, attnlstm_output_lease* out);
ATTNLSTM_FN(int32_t) attnlstm_release_output(attnlstm_handle* h, uint64_t token);
ATTNLSTM_FN(int32_t) attnlstm_end_step(attnlstm_handle* h);
/* Drain work; invalidate all outstanding leases and tickets. Not a rollback. */
ATTNLSTM_FN(int32_t) attnlstm_cancel_step(attnlstm_handle* h);
/* Idle only; cumulative counts since the most recent birth, retained on death. */
ATTNLSTM_FN(int32_t) attnlstm_net_stats(attnlstm_handle* h, int32_t net, attnlstm_stats* out);
#undef ATTNLSTM_FN
#ifdef __cplusplus
}
#endif
#endif
