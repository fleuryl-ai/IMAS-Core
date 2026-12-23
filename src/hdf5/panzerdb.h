/**
 * @file panzerdb.h
 * @brief PanzerDB: a high-performance, columnar, index-table-based HDF5 storage engine
 *        used by the IMAS-core HDF5 backend (v2) for reading and writing time-dependent
 *        scientific data in a flat, append-friendly layout.
 *
 * This header declares the PanzerDB class (the storage engine itself) and the small
 * helper types it exposes (Leaf, ChunkingConfig, ArrayLevel, PathComponents,
 * ChunkingStats). All read and write operations go through the single central
 * "/index" table; see the PanzerDB class documentation for the design rationale.
 */
#pragma once
#include <hdf5.h>
#include <cstring>
#if !H5_VERSION_GE(1, 14, 0)
// H5Pset_file_locking() only became public API in HDF5 1.14. Older 1.12.x
// releases have no equivalent entry point (locking is controlled by the
// caller's environment there), so keep a no-op compatibility shim.
inline herr_t H5Pset_file_locking(hid_t, hbool_t, hbool_t) { return 0; }
#endif
#if H5_VERSION_GE(1, 12, 0) && !H5_VERSION_GE(1, 14, 0) && !defined(H5_USE_110_API)
// HDF5 1.12.0's H5O_IS_TOKEN_UNDEF macro expands to HDmemcmp(), which is not
// declared in the public headers of that release. Use the standard memcmp.
#undef H5O_IS_TOKEN_UNDEF
#define H5O_IS_TOKEN_UNDEF(token) \
    (std::memcmp(&(token), &(H5O_TOKEN_UNDEF), sizeof(H5O_token_t)) == 0)
#endif
#if !H5_VERSION_GE(1, 12, 0) || defined(H5_USE_110_API)
typedef haddr_t H5O_token_t;
#define H5O_TOKEN_UNDEF HADDR_UNDEF
#define H5O_IS_TOKEN_UNDEF(tok) ((tok) == HADDR_UNDEF)

inline herr_t H5Otoken_cmp(hid_t, const H5O_token_t* token1, const H5O_token_t* token2, int* cmp_value) {
    if (*token1 < *token2) *cmp_value = -1;
    else if (*token1 > *token2) *cmp_value = 1;
    else *cmp_value = 0;
    return 0;
}

inline hid_t H5Oopen_by_token(hid_t loc_id, H5O_token_t token) {
    return H5Oopen_by_addr(loc_id, token);
}
#define H5F_ACC_SWMR_WRITE 0
#define H5F_ACC_SWMR_READ  0
#define H5F_LIBVER_V110    H5F_LIBVER_LATEST

inline herr_t H5Fstart_swmr_write(hid_t) { return 0; }
inline herr_t H5Dflush(hid_t obj_id) { return H5Fflush(obj_id, H5F_SCOPE_LOCAL); }
inline herr_t H5Drefresh(hid_t) { return 0; }
inline herr_t H5Oflush(hid_t obj_id) { return H5Fflush(obj_id, H5F_SCOPE_LOCAL); }
inline herr_t H5Orefresh(hid_t) { return 0; }
#endif
#include <string>
#include <vector>
#include <cstdint>
#include "al_exception.h"
#include <iostream>
#include <complex>
#include <numeric>
#include <algorithm> 
#include <unordered_map>
#include <unordered_set>
#include <list>
#include <map>
#include "metadata/metadata_extractor.h"

#include "direct_access_api.h" // for imas::direct_access::DataType (return type of getLeafType)

/**
 * @class PanzerDB
 * @brief A high-performance HDF5-based data storage engine.
 *
 * PanzerDB provides a high-level C++ interface for storing and retrieving large-scale
 * scientific data, designed as a replacement for the legacy HDF5 backend in the IMAS
 * data model. It uses a columnar storage approach, where data is organized by type
 * into flat, one-dimensional datasets, and a central index table maps structured data
 * paths to raw data offsets.
 *
 * Key Features:
 * - **Columnar Storage**: All data of the same type (e.g., double, int32) is appended
 *   to a single, large, chunked HDF5 dataset. An index table (`/index`) stores metadata
 *   for each data entry, including its path, shape, time index, and location (offset, count)
 *   in the raw data dataset. This design is highly efficient for both writing and for
 *   reading specific time slices or data subsets.
 *
 * - **Time Bases Stored Apart** (v4): the values of an IDS's time bases (`time`, and the
 *   per-element base of a dynamic AoS such as `profiles_1d/time`) go to a block of their
 *   own, `data_time_f64`, instead of the payload block. A base written one slice at a time
 *   would otherwise be interleaved with the payloads of every slice, which spreads it over
 *   the whole block: reading it back then decompresses every chunk of the block. The row
 *   carries which block its offset belongs to (`Leaf::block`); see rawDatasetFor().
 *
 * - **Per-step scalars stored apart** (v5): the same argument holds for any node that
 *   stores ONE value per time step -- a 0-D signal over time such as
 *   `global_quantities.ip`. Written slice by slice it is interleaved with the payloads,
 *   one value per AoS element, so its 8000 rows sit one per 18001 slots across a
 *   144 M-slot block and reading the series back decompresses every chunk of it
 *   (measured: 143 990 000 elements read to recover 8 000 doubles, one extra pass over
 *   the block, 799.8 MiB and 3.11 s on a whole-IDS get(); to_improve.md point 31).
 *   Such rows go to a block of their own per type: `data_scalar_f64`,
 *   `data_scalar_i32`, `data_scalar_c128`.
 *
 * - **Array of Structures (AoS) Emulation**: PanzerDB emulates complex, nested data
 *   structures (Arrays of Structures) using a path-based system. For example, a path
 *   like "profiles_1d/0/ion/0/density" represents a specific data node within a
 *   hierarchical structure.
 *
 * - **Static and Dynamic AoS**: It supports both statically-sized AoS (size known at
 *   creation) and dynamically-sized AoS (size grows over time). Dynamic AoS are ideal
 *   for time-evolving data, where each "slice" corresponds to a new time step.
 *
 * - **Optimized I/O**:
 *   - **Write Buffering**: Data writes are buffered in memory and flushed to disk in
 *     large, contiguous blocks, minimizing the number of costly HDF5 I/O operations.
 *   - **Dynamic Chunking**: HDF5 chunk sizes are automatically configured based on a
 *     "usage hint" (e.g., "time_series", "bulk_write", "interactive") to optimize
 *     performance for the intended access pattern.
 *   - **Optimized Reads**: Features a fast, cached index (`getLeaves`), direct-to-buffer
 *     hyperslab reads (`readSliceDirect`), and batched reads for multiple data blocks
 *     (`readLeavesUnion`).
 *
 * - **Time-Series Data Handling**: Provides first-class support for time-dependent data,
 *   including efficient time-based lookups and data interpolation (`readInterpolatedData`).
 *
 * - **Flexible Instantiation**: Can be instantiated to manage an entire HDF5 file or to
 *   operate within a specific HDF5 group, allowing it to be seamlessly embedded into
 *   existing HDF5 file structures.
 *
 * - **Multiple Open Modes**:
 *   - `WRITE`: Creates a new file, truncating if it exists.
 *   - `APPEND`: Opens an existing file for reading and writing, preserving its content.
 *   - `READ`: Opens an existing file for read-only access.
 */

/**
 * @struct ChunkingConfig
 * @brief Holds configuration parameters for HDF5 chunking, compression, and caching.
 *
 * This structure allows fine-tuning of storage performance by adjusting how data
 * is laid out on disk and cached in memory.
 */
struct ChunkingConfig {
    // Index table chunking
    size_t index_chunk_rows = 8192;           // Number of rows per chunk
    
    // Data chunking (by type)
    size_t data_chunk_f64 = 131072;           // 1 MB per chunk (131k doubles)
    size_t data_chunk_i32 = 262144;           // 1 MB per chunk (262k int32)
    size_t data_chunk_c128 = 65536;           // 1 MB per chunk (65k complex)
    size_t data_chunk_str = 128;             // 128 strings per chunk (~64 KB for fixed 512B elements)

    // Time-base block (data_time_f64) chunking. Deliberately small and NOT tied to
    // the usage profile: a time base is appended a few values at a time (one
    // putSlice() = one flush = one H5Dset_extent + write), and flush()'s cost is the
    // re-compression of the tail chunk (to_improve.md point 23). 512 doubles = 4 KiB
    // keeps that tail re-compression negligible while a full read of an 8000-step
    // base still costs 16 chunks instead of the 2198 the scatter in data_raw_f64
    // used to touch.
    size_t data_chunk_time = 512;

    // Per-step-scalar block (data_scalar_*, v5) chunking. Same reasoning as the
    // time-base block: such a node is appended one value per slice, and a flush
    // re-compresses the tail chunk, so a small chunk keeps that cost negligible.
    // The whole series is still one read: 8000 values is 16 chunks of 512.
    size_t data_chunk_scalar = 512;

    // Path chunking
    size_t path_chunk_entries = 8192;         // 8k paths per chunk
    
    // Compression settings
    bool enable_compression = true;
    int compression_level = 6;                // 0-9, 6 is a good compromise
    
    // Cache settings (HDF5 metadata cache)
    size_t chunk_cache_size = 64 * 1024 * 1024;     // 64 MB
    size_t chunk_cache_nslots = 10007;               // Prime number for hash
    double chunk_cache_w0 = 0.75;                    // Eviction granularity (0..1)
};

/**
 * @struct ArrayLevel
 * @brief Descriptor of one level (element) on the AoS iteration stack.
 *
 * An ArrayLevel represents one AoS in the hierarchy of beginArray()/endArray()
 * calls currently open. It is both the record kept on `array_stack` and the
 * argument of the "manual" beginArray(ArrayLevel&) overload.
 */
struct ArrayLevel {
    std::string name;              // Name of this AoS (e.g. "ion").
    std::string saved_path_prefix; // Path prefix before entering this level (restored by endArray()).
    std::string timebase;          // Time base (non-empty only for dynamic AoS).
    bool is_dynamic = false;       // True if this AoS is time-evolving.
    size_t declared_size = 0;      // Fixed size of a static AoS (0 for dynamic).
    size_t current_index = 0;      // Index of the element currently being processed.
    size_t actual_count = 0;       // Number of elements actually written so far.
    bool had_write = false;        // True if at least one data node was written at this level.

    // Full path of the AoS (for lookup in aos_time_counters).
    std::string aos_full_path;

    // Row position in /index of this AoS's meta-node, assigned by beginArray.
    // Children record it as their parent_id so parent_path can be rebuilt on read
    // without duplicating the full parent text on every leaf.
    uint64_t container_row_id = 0;
};

// Sentinel for the parent_id column of a root row (no enclosing AoS meta node).
inline constexpr uint64_t PANZER_NO_PARENT_ROW = 0xFFFFFFFFFFFFFFFFULL;

// Number of columns of the central /index table (v2 current layout):
//   0 ndim | 1..6 shape[6] | 7 time_index | 8 offset | 9 count | 10 flags | 11 parent_id
// Legacy files may still carry 14 columns (leading "type" and trailing
// "index_value" columns, never read back); getLeaves() detects the stride
// from the dataset extent and maps both layouts.
inline constexpr uint64_t PANZER_INDEX_COLUMNS = 12;

// Index-table format versions, persisted as the "index_version" attribute of the
// /index dataset. Files without the attribute are v2 (12 columns) or legacy
// (14 columns), inferred from the dataset extent.
//   v2 (2): 12 u64 columns + /paths row-aligned (256B fixed C_S1 per row).
//   v3 (3): 7 packed u64 columns + interned paths in /path_table (unique texts).
//   v4 (4): v3 packing + a raw block of its own for time bases (Leaf::block).
//   v5 (5): v4 + a raw block of its own for one-value-per-step nodes
//           (data_scalar_f64/_i32/_c128); Leaf::block widens to two bits.
// New files are written v5; APPEND keeps the layout of the file it opens.
// A pre-v4 build CANNOT read a v4 or v5 file: it does not recognise the stamp, so it
// falls back to the v2 column map on a 7-column table and decodes garbage. That
// is accepted on purpose (no v2 file is in the field); the reader here refuses
// anything above PANZER_INDEX_VERSION_V5 so the same mistake cannot happen again
// against a future format. A v4 build reading a v5 file would read the block bit as
// 0 or 1 and send a scalar row to data_raw_f64 -- wrong numbers, hence the stamp.
inline constexpr uint32_t PANZER_INDEX_VERSION_V2 = 2;
inline constexpr uint32_t PANZER_INDEX_VERSION_V3 = 3;
inline constexpr uint32_t PANZER_INDEX_VERSION_V4 = 4;
inline constexpr uint32_t PANZER_INDEX_VERSION_V5 = 5;
inline constexpr uint64_t PANZER_INDEX_COLUMNS_V3 = 7;
inline constexpr uint32_t PANZER_NO_PARENT_ROW_V3 = 0xFFFFFFFFu;
inline constexpr uint32_t PANZER_NO_PATH_ROW_V3 = 0xFFFFFFFFu;

// Name of the raw block holding time-base values (v4). It is a second
// FLOAT64 block with its own append cursor, so the values of a base written
// slice by slice stay contiguous instead of being scattered one per payload
// block across data_raw_f64 (measured: 8000 values of a core_profiles time
// base spread over 144M doubles -> every chunk of the block decompressed just
// to read them; see to_improve.md point 24 and 30).
inline constexpr const char *PANZER_TIME_DATASET = "data_time_f64";

// Names of the raw blocks holding nodes that store one value per time step (v5),
// one per numeric type. Same argument as PANZER_TIME_DATASET, same remedy: the
// series keeps its own append cursor, so reading a whole series back is one
// contiguous read instead of one value per chunk of the payload block.
// See to_improve.md point 31.
inline constexpr const char *PANZER_SCALAR_DATASET_F64  = "data_scalar_f64";
inline constexpr const char *PANZER_SCALAR_DATASET_I32  = "data_scalar_i32";
inline constexpr const char *PANZER_SCALAR_DATASET_C128 = "data_scalar_c128";

// v3 row packing inside the 7 u64 columns (see PANZER_INDEX_COLUMNS_V3):
//   col0 offset(u64) | col1 count(u64)
//   col2 path_id(u32 low) | parent_id(u32 high, 0xFFFFFFFF = no parent)
//   col3 time_index(u32 low) | (flags | ndim<<8 | block<<12)(u32 high)
//   col4 shape[0] | shape[1]<<32   col5 shape[2] | shape[3]<<32   col6 shape[4] | shape[5]<<32
// Leaf::flags stays (kind | dtype<<4); ndim is recovered from bits 8..11 of the
// stored word and the raw block selector from bits 12..13 (PANZER_V3_BLOCK_BITS),
// both masked out before reaching the public Leaf. Those bits must NOT enter
// Leaf::flags: the data type is read as flags>>4 all over the read path.
// Before v5 the selector only ever held 0 or 1, so bit 13 stayed clear.
inline constexpr uint64_t PANZER_V3_NDIM_SHIFT = 8;
inline constexpr uint64_t PANZER_V3_BLOCK_SHIFT = 12;
inline constexpr uint64_t PANZER_V3_BLOCK_BITS = 0x3ULL;

/**
 * @struct PathComponents
 * @brief Parsed components of an instance path inside a (possibly dynamic) AoS.
 *
 * Splits e.g. "profiles_2d/3/ion/1/state/2/z_min" into
 * prefix="profiles_2d", index_str="3", suffix="/ion/1/state/2/z_min",
 * so that the AoS index can be substituted when resolving dynamic nodes.
 */

struct PathComponents {
    std::string prefix;      // "profiles_2d"
    std::string index_str;   // "3"
    std::string suffix;      // "/ion/1/state/2/z_min"
    bool has_index;

    PathComponents() : has_index(false) {}
};

/**
 * @struct ChunkingStats
 * @brief Aggregate I/O counters exposed for diagnostics (getChunkingStats()).
 *
 * All counters are cumulative for the life of the PanzerDB instance.
 */
struct ChunkingStats {
    size_t total_chunks_written = 0;
    size_t total_chunks_read = 0;
    size_t total_bytes_written = 0;
    size_t total_bytes_read = 0;
    size_t compression_ratio = 100;  // Percentage (100 = no compression)
};

class PanzerDB {
public:
    /**
     * @struct Leaf
     * @brief One entry of the PanzerDB index table: a fully self-describing data node.
     *
     * Each leaf corresponds to one row of the central "/index" dataset and holds every
     * piece of metadata needed to locate, interpret and read one logical node
     * (a static tensor, one chunk of a time signal, or an Array-of-Structures meta-node).
     *
     * Notes:
     * - `path` / `parent_path` are zero-copy views into the internal path storage
     *   (the cached_paths_blocks). They are valid only while the leaf cache lives;
     *   copy them out if you need to keep them longer. The cache dies at the next
     *   getLeaves() rebuild, which bumps leaf_cache_generation() so index
     *   consumers can detect it instead of dereferencing stale views.
     * - The low 4 bits of `flags` encode the node role, the upper bits encode the
     *   stored data type (see DataType). Typical values in production:
     *   flags = 0        : normal data node (double)
     *   flags = 4        : data node of type (4>>4)=INT32, etc.
     *   flags = 2        : static AoS meta-node (no raw data, size in `shape[0]`)
     *   flags = 3        : dynamic AoS meta-node (time-evolving; see aos_time_counters)
     *   flags = 1        : explicitly preserved empty node.
     * - `shape` is inline storage (no per-leaf allocation — the index cache is
     *   rebuilt on every flush/SWMR refresh and holds 10^5-10^7 leaves; a
     *   std::vector there meant one malloc per row). Iterate with `shape_span()`
     *   or index `shape[0..ndim-1]`.
     */
    struct Leaf {
        uint64_t shape[6] = {0, 0, 0, 0, 0, 0}; // Dimensions of a single time slice (ndim==0 for scalars/meta-nodes).
        uint8_t  ndim = 0;                      // Number of meaningful entries in `shape` (<= 6).
        uint64_t time_index = 0;        // First time step stored in this leaf (0 for static data).
        std::string_view path;          // Full instance path, e.g. "profiles_1d/0/ion/0/density".
        std::string_view parent_path;   // Path of the immediate parent node.
        uint64_t offset = 0;            // Element offset of this leaf inside its raw data dataset.
        uint64_t count = 0;             // Number of stored elements (slice_volume * n_time_steps).
        uint64_t flags = 0;             // low 4 bits: node kind; upper bits: DataType. See struct doc.
        // Which raw block `offset` addresses: 0 = the block of this leaf's data type
        // (data_raw_f64/_i32/_c128/_str), 1 = the time-base block (data_time_f64),
        // 2 = the per-step-scalar block (data_scalar_f64/_i32/_c128). Only v4 files
        // can carry 1, only v5 files 2; every other layout leaves it at 0. Use
        // rawDatasetFor()/rawExtentFor() instead of picking a dataset by type.
        uint8_t block = 0;
        bool is_empty = false;          // Convenience flag mirroring (flags & 0xF) == 1.
        uint64_t row_id = 0;            // Position in /index (= getLeaves() vector index). Used for span-table lookup.

        /**
         * @brief Borrowed view over the meaningful prefix of `shape`, mimicking
         *        the read-only surface of the former std::vector member
         *        (size/empty/[]/range-for). Valid as long as the leaf cache lives.
         */
        struct ShapeView {
            const uint64_t* p;
            size_t n;
            size_t size() const { return n; }
            bool empty() const { return n == 0; }
            const uint64_t& operator[](size_t i) const { return p[i]; }
            const uint64_t* begin() const { return p; }
            const uint64_t* end() const { return p + n; }
        };
        ShapeView shape_span() const { return ShapeView{shape, ndim}; }
    };

    /**
     * @brief One entry in the span table for a list element whose length exceeds
     *        a single STRING_MAX_LEN-1 slot and is therefore chunked across
     *        slot_span consecutive 512B slots in data_raw_str.
     */
    struct SpanEntry {
        uint64_t element_idx;   // 0-based position in the logical list.
        uint64_t slot_offset;   // Offset (in 512B slots) from leaf.offset to this element's first slot.
        uint64_t slot_span;     // Number of 512B slots this element occupies (1 = compact, >1 = chunked).
    };

private:

    hid_t file_id = -1;
    // SWMR commit barrier batching (see setSWMRFlushEvery()): flush() pays the
    // global H5Fflush on every N-th call; close() forces the last one. Seeded from
    // the PANZER_FLUSH_EVERY environment variable (1 = the historical behaviour).
    size_t swmr_flush_every = 1;
    size_t swmr_flushes_since_barrier = 0;

    // Bounded payload buffers: when the total pending bytes across the data_raw_*
    // payload buffers reach this threshold, flushPayloadBuffers() writes them to
    // their datasets (payload only — the index commit, path table, spans and SWMR
    // barriers stay with the final flush()). This bounds the writer's memory during
    // a big one-shot put() to ~threshold instead of the whole payload (the tree
    // plus a full payload copy exceeded the 32 GiB cgroup at 80000x2000).
    // 0 = unbounded (historical behaviour). Seeded from PANZER_BUFFER_FLUSH_MIB.
    size_t buffer_flush_threshold_bytes = 256u << 20;

    // Write-intent marker (to_improve point 36): /write_intent, a one-element
    // dataset created at file creation (or at an APPEND finding zero committed
    // rows) and flushed before any payload can land; the first committing
    // flush() — or a clean empty close() — lifts it. True while THIS engine
    // holds the duty to lift it, so flush()/close() pay one bool check instead
    // of a link lookup on the per-slice hot path.
    bool write_intent_present = false;
    /// The file THIS engine opened (filename constructor), kept open for its whole
    /// lifetime even when init() descends into the group holding /index: closing it
    /// is this engine's job, and leaving it registered makes HDF5 segfault at
    /// library termination (see close()).
    hid_t owned_file_id = -1;
    hid_t index_dset = -1;
    hid_t paths_dset = -1;          // v2/legacy only (row-aligned full path text)
    hid_t parent_paths_dset = -1;   // gone since M1; kept as an invalid handle
    hid_t path_table_dset = -1;     // v3 only: interned unique path texts

    // Index-table format version in effect for this file (see the
    // PANZER_INDEX_VERSION_* constants). init() reads the "index_version"
    // attribute of /index; missing attribute => v2/legacy inferred from extent.
    uint32_t index_version = PANZER_INDEX_VERSION_V2;

    // v3 writer side: path interning.
    std::unordered_map<std::string, uint32_t> path_id_map; // text -> /path_table id
    std::vector<char> path_text_buffer;                    // new unique texts, PATH_MAX_LEN each
    uint32_t next_path_id = 0;

    // Datasets for each data type
    mutable hid_t data_dset_f64 = -1; // double
    mutable hid_t data_dset_i32 = -1; // int64_t
    mutable hid_t data_dset_c128 = -1; // complex
    mutable hid_t data_dset_str = -1; // string
    // Time-base block (v4): the values of an IDS's time bases live here, in a
    // FLOAT64 block with its own append cursor. See PANZER_TIME_DATASET.
    mutable hid_t data_dset_time = -1; // time bases (double)
    // Per-step-scalar blocks (v5): a node that stores one value per time step
    // (a 0-D signal over time such as global_quantities.ip) is appended here,
    // one block per numeric type, each with its own append cursor. Without it
    // those rows sit one per AoS element inside data_raw_*, and reading the
    // series back decompresses every chunk of that block.
    // See PANZER_SCALAR_DATASET_F64 / _I32 / _C128 and to_improve.md point 31.
    mutable hid_t data_dset_scalar_f64 = -1;  // per-step scalars (double)
    mutable hid_t data_dset_scalar_i32 = -1;  // per-step scalars (int32)
    mutable hid_t data_dset_scalar_c128 = -1; // per-step scalars (complex)
    // Span-table dataset (only for list elements > STRING_MAX_LEN-1; empty if all compact)
    hid_t list_spans_dset = -1;
    std::vector<uint64_t> list_spans_buffer;   // 4 u64s per entry (row_id, element_idx, slot_offset, slot_span)
    mutable std::unordered_map<uint64_t, std::vector<SpanEntry>> cached_list_spans;
    mutable bool list_spans_loaded = false;

    // Cache for dataset sizes to avoid H5Dget_space calls
    hsize_t disk_size_f64 = 0;
    hsize_t disk_size_i32 = 0;
    hsize_t disk_size_c128 = 0;
    hsize_t disk_size_str = 0;
    hsize_t disk_size_time = 0;
    hsize_t disk_size_scalar_f64 = 0;
    hsize_t disk_size_scalar_i32 = 0;
    hsize_t disk_size_scalar_c128 = 0;

    /**
     * @brief (Re)loads the on-disk size of every raw data dataset into disk_size_*.
     * @note Called once after opening (WRITE or APPEND) and after each flush(), so
     *       that append offsets (disk_size_* + in-memory buffer size) stay correct.
     */
    void updateDiskSizes();

    /**
     * @brief Writes every non-empty data_raw_* payload buffer to its dataset at the
     *        current extent, advances the disk_size_* cursors and clears the buffers.
     * @note Payload ONLY (the bounded-payload partial flush): index_buffer — the
     *       commit marker — paths_buffer, path_text_buffer, list spans,
     *       leaves_cache_valid and the SWMR barrier are left to flush(). A crash
     *       after a partial flush can only leave unindexed payload slack, the same
     *       invariant flush() documents. Offsets stay correct by induction: every
     *       element's physical position is disk_size_* + buffer index, and a partial
     *       flush advances disk_size_* by exactly what it wrote (append-only).
     */
    void flushPayloadBuffers();

    /// Create (or adopt) the /write_intent marker and make it durable — the
    /// interrupted-write protocol is documented at the implementation.
    void writeIntentMarker();

    /// Total pending bytes across the eight payload buffers (O(1)); the partial-flush trigger quantity.
    size_t payload_buffer_bytes() const;

    std::unordered_map<std::string, uint64_t> aos_time_counters;
    // Snapshot of aos_time_counters taken AFTER restoreTimeContext() (i.e. the
    // values derived from data already in the file, before this session's writes).
    // Used by the writer to distinguish a FRESH signal (created this session) from a
    // CONTINUING one (already has slices in the file): only a continuing signal can
    // be "lagging" its timebase and legitimately needs the time_next-1 catch-up anchor.
    // Empty on a fresh WRITE file (restoreTimeContext is not called), so every signal
    // there is treated as fresh.
    std::unordered_map<std::string, uint64_t> file_time_base;
    std::string dynamic_level;
    std::vector<std::string> current_path;
    std::string path_prefix;
    std::vector<ArrayLevel> array_stack;

    bool preserve_empty_nodes = false;
    bool last_level_had_write = false;
    bool should_close_loc_id = false;

    // Running /index row id. In WRITE mode it starts at 0; in APPEND mode it is
    // seeded from the on-disk /index row count so appended rows keep the same ids
    // a later READ observes (parent-first ordering).
    uint64_t next_row_id = 0;

    // Column count of the /index table in effect for this file: legacy files
    // still carry the 14-column layout (never-read "type" + "index_value" columns)
    // and must be appended to with the same layout; new files use the 12-column
    // one (PANZER_INDEX_COLUMNS). init() reads the real extent in APPEND mode.
    uint64_t index_cols = PANZER_INDEX_COLUMNS;

    // RAM Buffers (only what is necessary)
    std::vector<uint64_t> index_buffer;   // PANZER_INDEX_COLUMNS columns/row (see constant)
    std::vector<double> data_buffer_f64;
    std::vector<int32_t> data_buffer_i32;
    std::vector<std::complex<double>> data_buffer_c128;
    std::vector<std::string> data_buffer_str;
    std::vector<double> data_buffer_time;   // time-base values (v4, see PANZER_TIME_DATASET)
    std::vector<double> data_buffer_scalar_f64;   // per-step scalars (v5, double)
    std::vector<int32_t> data_buffer_scalar_i32;  // per-step scalars (v5, int32)
    std::vector<std::complex<double>> data_buffer_scalar_c128; // per-step scalars (v5, complex)

    std::vector<char> paths_buffer;       // Buffer for plain text paths (fixed size)
    std::vector<char> parent_paths_buffer;

     // Constants for buffer management
    static constexpr size_t INITIAL_INDEX_BUFFER_SIZE = 1000;      
    static constexpr size_t INITIAL_DATA_BUFFER_SIZE = 8192;       
    static constexpr size_t INITIAL_STRING_BUFFER_SIZE = 512;      
    static constexpr size_t BUFFER_GROWTH_FACTOR = 2;              
    
    // Cache to avoid reconstructions
    /**
     * @brief Joins the given AoS stack levels into a single fully-qualified path.
     *        Root-to-leaf order is preserved.
     * @param stack_vector The AoS levels, from root to the current level.
     * @return The joined path string (e.g. "profiles_1d/3/ion").
     */
    std::string buildPathFromStack(const std::vector<ArrayLevel>& stack_vector) const;

    mutable std::string cached_dynamic_aos_path;
    mutable bool dynamic_aos_path_valid = false;

    /**
     * @brief Invalidates the cached dynamic-AoS path so it is recomputed on next use.
     * @note Called by every beginArray()/endArray() variant because the active
     *       dynamic AoS can change whenever the stack changes.
     */
    void invalidateDynamicAOSCache();
    
    /**
     * @brief Grows an in-memory write buffer to hold at least `required_space` elements.
     * @param required_space Minimum number of elements the buffer must be able to hold.
     */
    void growBufferIfNeeded(size_t required_space);

    /**
     * @brief Appends the buffered complex values into the complex raw dataset via the writer.
     */
    void flushComplexBuffer();

    /**
     * @brief Appends the buffered string values into the string raw dataset via the writer.
     */
    void flushStringBuffer() ;

    /**
     * @brief Appends a chunk of plain-text path entries into the given path dataset.
     * @param dataset_id Target path dataset (paths_dset or parent_paths_dset).
     * @param buffer The path characters to append (PATH_MAX_LEN per entry).
     */
    void flushPathBuffer(hid_t dataset_id, std::vector<char>& buffer);

    /**
     * @brief Appends a chunk of numeric values into a given raw data dataset.
     * @tparam T Value type (double, int32_t, std::complex<double>).
     * @param dataset_id Target raw data dataset.
     * @param buffer The values to append.
     * @param h5_type The matching native HDF5 type id.
     */
    template<typename T>
    void flushDataBuffer(hid_t dataset_id, std::vector<T>& buffer, hid_t h5_type);
   

    // Cache for reading
    mutable std::vector<Leaf> cached_leaves;
    mutable bool leaves_cache_valid = false;
    // Bumped by getLeaves() right where the previous cache content is destroyed:
    // index consumers (ReadIndex) compare it to know their Leaf*/string_view
    // caches went stale instead of dereferencing them (to_improve.md point 6).
    mutable uint64_t leaf_cache_gen = 0;

    /**
     * @brief Whole dynamic signals this engine already read, keyed by path.
     *
     * A time base written slice by slice is stored as one row per time step,
     * interleaved with the payloads that separate those steps, so reading it once
     * touches every chunk of the raw dataset: a session reading N slices would pay
     * that full pass N times (to_improve.md point 24). The payload is therefore kept
     * here, and parked with the decoded index (IndexHandoff) so it survives the
     * per-operation engines of one read session.
     *
     * Validity is the index state it was derived from: `whole_signals_gen` must match
     * leaf_cache_gen (a rebuild drops the leaves) and `whole_signals_rows` must match
     * index_rows_loaded (an append adds rows this map has never seen).
     */
    mutable std::unordered_map<std::string, std::vector<double>> whole_signals;
    mutable uint64_t whole_signals_gen = 0;
    mutable uint64_t whole_signals_rows = 0;

    // A union read whose range dwarfs the elements it recovers means the rows are
    // scattered across a raw block (the pre-v4 time-base pattern). readLeavesUnion
    // says so once per file: the symptom is a multi-second call with no explanation,
    // and repeating it on every slice read of a campaign buries the log.
    mutable bool scatter_warning_issued = false;

    /**
     * @brief Paths found to hold no slice at any index of a given time base.
     *
     * A read of an optional signal this IDS does not carry has to scan the whole time
     * base before it can say so, and the AL re-asks the same signals on every slice
     * read: that made one getSlice cost a pass over the time base per absent signal
     * (to_improve.md point 24). Within one pair of scans the answer does not depend on
     * which index was asked for, so the entry is path -> the time-base length that was
     * covered; a later read whose time base reaches further re-probes instead of
     * inheriting the -1. Validity follows whole_signals (same decoded state).
     */
    mutable std::unordered_map<std::string, long long> no_slice_at_any_index;
    mutable uint64_t no_slice_gen = 0;
    mutable uint64_t no_slice_rows = 0;

    /**
     * @brief Per dynamic AoS root: the path tails this file actually carries under it.
     *
     * A dynamic AoS element is addressed by its time index, so a request for
     * `<root>/<something>/<tail>` is probed as `<root>/<index><tail>` for every index
     * of the time base when neither the direct nor the index-dropped path exists. That
     * probe answers nothing for a signal this file does not hold, yet it costs one
     * substituted path (and one hash of it) per step of the time base: measured on
     * 54924 occurrence 3, 501 of the 535 paths one getSlice asks for are absent, which
     * is 8.1M probes and 402 of the 424 CPU-ms of the first slice read of a process.
     *
     * Whether such a path can hold a row at ANY index is a property of the decoded
     * table, not of the requested index, so the tails are collected here once per
     * decoded state (`<root>` -> {`<tail>`...}) and the question becomes one lookup.
     * The views point into the same path blocks as `leaf_lookup` keys, so they follow
     * leaf_cache_gen / index_rows_loaded exactly like the caches above.
     */
    mutable std::unordered_map<std::string, std::unordered_set<std::string_view>> dynamic_aos_tails;
    mutable uint64_t dynamic_tails_gen = 0;
    mutable uint64_t dynamic_tails_rows = 0;
    // "the map above was built for that state", not just "the stamps match": a map left
    // empty because no absent path was ever asked for must not be read as "no family".
    mutable bool dynamic_tails_built = false;

    mutable std::list<std::vector<char>> cached_paths_blocks;
    mutable std::list<std::vector<char>> cached_parent_paths_blocks;
    mutable std::unordered_map<std::string_view, std::vector<size_t>> leaf_lookup;
    mutable std::unordered_map<std::string_view, std::vector<size_t>> parent_lookup;
    mutable std::vector<std::string> cached_dynamic_aos_roots;

    // Subset of `leaf_lookup` whose rows cannot be narrowed by time (rows not in
    // increasing, non-overlapping time_index order, or meta rows among data rows).
    // Recorded row by row while leaf_lookup is built; see rowsForTime().
    mutable std::unordered_set<std::string_view> time_lookup_unsafe_paths;

    /**
     * @brief Borrowed view over the index rows of one path that can hold a time
     *        step, so callers can keep iterating row indices directly.
     */
    struct RowSlice {
        const size_t* p;
        size_t n;
        const size_t* begin() const { return p; }
        const size_t* end() const { return p + n; }
    };

    /**
     * @brief Narrows `leaf_lookup[path]` down to the row(s) that can hold a step.
     *
     * One signal written slice by slice appears as one /index row per time slice,
     * all sharing the same path, so that list can hold tens of thousands of rows.
     * Their stored time ranges increase without overlapping, so the covering row
     * is located by binary search (the full sweep made a single get() O(n_slices)
     * per node, and a full time-range get() O(n_slices^2)). Paths whose rows do
     * not satisfy that order are returned whole, keeping the sweep.
     *
     * Borrowed from the leaf cache: use it immediately, before the next
     * getLeaves() rebuild.
     */
    RowSlice rowsForTime(std::string_view path, int64_t time_index) const;

    // For each dynamic AoS root: the EXCLUSIVE end of the time range covered
    // by ALL of its descendants (any depth), i.e. max(time_index + steps),
    // built in getLeaves(). Used by getAOSShape so a dynamic AoS that only
    // contains nested static AoS (e.g. time_slice/ggd/theta/values) still
    // reports the correct size, and so multi-step rows (bulk numeric writes,
    // run-grouped string writes) contribute their whole span.
    mutable std::unordered_map<std::string_view, uint64_t> max_time_at_dynamic_root;

    // Reusable scratch buffers to avoid repetitive malloc/free on reads
    mutable std::vector<double> scratch_f64;
    mutable std::vector<std::string> scratch_str;

    // Metadata leaves (paths holding a "@key" suffix) keyed by their schema path:
    // built in getLeaves() so readMetadata() resolves a node's @keys with one
    // hash lookup instead of scanning every leaf of the file.
    // Values are indices into cached_leaves (Leaf* would dangle during the build
    // loop, the vector still grows there).
    mutable std::unordered_map<std::string_view, std::vector<size_t>> metadata_by_schema;

    // ── Index handoff between engine instances on one file ───────────────
    // /index and /paths are append-only, and reading them dominates the cost of
    // opening an engine (measured: decoding 171k rows costs ~100 ms, a third of
    // it inflating the tables). A writer using SLICE_OP builds a fresh engine per
    // time step, which made the whole write quadratic in the number of rows.
    // The parsed state therefore survives the engine that built it: close() hands
    // it over, the next init() on the same file takes it back and only reads the
    // rows appended since.
    /**
     * @brief How many /index rows and path rows the current leaf cache covers.
     *        Zero when the cache was not inherited from a previous engine.
     */
    mutable uint64_t index_rows_loaded = 0;
    mutable uint64_t index_paths_loaded = 0;
    /// offset/count of the last /index row the cache consumed: lets the next
    /// engine verify the cached prefix is still the on-disk prefix before it
    /// appends onto it (a rewrite that reused the row count would not pass).
    mutable uint64_t index_last_offset = 0;
    mutable uint64_t index_last_count = 0;
    /// Which file and which /index this engine reads, recorded in init(): the AL
    /// closes the group the engine hangs on before PanzerDB::close() runs, so the
    /// handles are already gone by handoff time and the identity has to be the one
    /// noted while they were alive.
    std::string index_file_name;
    #if H5_VERSION_GE(1, 12, 0) && !defined(H5_USE_110_API)
        H5O_token_t index_token = H5O_TOKEN_UNDEF;
    #else
        haddr_t index_token = HADDR_UNDEF;
    #endif

    /** Parsed index state of one file, parked here while no engine holds it. */
    struct IndexHandoff {
        std::string key;            // HDF5 file name the state was read from
        //H5O_token_t index_token = H5O_TOKEN_UNDEF;  
        #if H5_VERSION_GE(1, 12, 0) && !defined(H5_USE_110_API)
            H5O_token_t index_token = H5O_TOKEN_UNDEF; // identity of the /index it came from
        #else
            haddr_t index_token = HADDR_UNDEF; // identity of the /index it came from
        #endif
        uint64_t rows = 0;          // /index rows the state covers
        uint64_t paths = 0;         // rows of /paths (v2) or /path_table (v3)
        uint64_t last_offset = 0;   // offset/count of the last row read: prefix check
        uint64_t last_count = 0;
        uint64_t generation = 0;    // leaf_cache_gen at handoff time
        bool valid = false;
        std::vector<Leaf> leaves;
        std::list<std::vector<char>> paths_blocks;
        std::list<std::vector<char>> parent_paths_blocks;
        std::unordered_map<std::string_view, std::vector<size_t>> leaf_lookup;
        std::unordered_map<std::string_view, std::vector<size_t>> parent_lookup;
        std::unordered_map<std::string_view, std::vector<size_t>> metadata_by_schema;
        std::unordered_map<std::string_view, uint64_t> max_time_at_dynamic_root;
        std::unordered_set<std::string_view> time_lookup_unsafe_paths;
        std::vector<std::string> dynamic_aos_roots;
        // Whole dynamic signals this engine had already read (the time bases). They are
        // derived from the same decoded state, so they inherit this slot's identity guard
        // and travel with it; see whole_signals below.
        std::unordered_map<std::string, std::vector<double>> whole_signals;
        // Paths already found to hold no slice at any index of a given time base, with
        // the length that was covered; same reasoning as whole_signals, and the same
        // work would otherwise be redone for every slice read of the session.
        std::unordered_map<std::string, long long> no_slice_paths;
        // Per-root "how many time steps so far" counters, which restoreTimeContext()
        // would otherwise rebuild from every leaf of the table at each open.
        std::unordered_map<std::string, uint64_t> aos_time_counters;
        // Which path tails exist under each dynamic AoS root — the answers
        // dynamicAosFamilyHasRows() gives without walking the time base. Its views point
        // into paths_blocks just above, so the two are always swapped together.
        std::unordered_map<std::string, std::unordered_set<std::string_view>> aos_tails;
        bool tails_built = false;
    };

    /// The single parked state this thread owns (replaced when another file opens).
    static IndexHandoff& indexHandoff();
    /// Takes the parked state back if it belongs to this file and to this /index.
    /// Called by init() before the index is read. Returns true when what was adopted
    /// covers every row the table holds now, so nothing has to be recomputed from the
    /// rows (restoreTimeContext can be skipped); false when nothing was adopted or the
    /// table grew since.
    bool adoptIndexHandoff();
    /// Parks the parsed state so the next engine on this file can reuse it.
    /// Called by close(), while the file handle is still usable.
    void handBackIndexHandoff();

    std::unordered_set<std::string> written_metadata_schema_paths;

    /**
     * @brief Rebuilds max_time_at_dynamic_root from the currently cached leaves:
     *        for every dynamic AoS root, the max time_index of ALL descendant
     *        data leaves (any depth).
     * @note Called once per cache (re)build, by getLeaves().
     */
    void rebuildDynamicRootTimeIndex() const;

    /**
     * @brief Splits `path` relative to the `aos_path` root (dynamic AoS path substitution).
     * @param path     The full instance path to parse.
     * @param aos_path The AoS root it belongs to.
     * @return The parsed prefix / index / suffix components.
     */
    PathComponents parsePath(const std::string& path,
                                    const std::string& aos_path) const;

    ChunkingConfig chunk_config;
    // Process-wide chunking override installed by setDefaultChunkingConfig();
    // init() prefers it over the usage-hint defaults.
    static ChunkingConfig s_default_chunk_config;
    static bool s_has_default_chunk_config;

    /**
     * @brief Applies a chunking/compression configuration preset selected by a usage hint.
     * @param usage_hint One of "time_series", "array_of_structures", "bulk_write",
     *                   "interactive", or an empty string for the default preset.
     */
    void configureChunking(const std::string& usage_hint);

    /**
     * @brief Creates a chunked (and optionally deflated) HDF5 dataset with the given layout.
     * @param name             Name of the dataset under the PanzerDB root location.
     * @param type             HDF5 native type id.
     * @param chunk_size       Number of elements per chunk (1-D layout).
     * @param enable_compression If true, applies GZIP at chunk_config.compression_level.
     * @param dapl             Data access property list (chunk cache), or H5P_DEFAULT.
     * @return The new dataset id (>=0), or a negative id on failure.
     */
    hid_t createOptimizedDataset(const std::string& name,
                                   hid_t type,
                                   size_t chunk_size,
                                   bool enable_compression,
                                   hid_t dapl = H5P_DEFAULT);

    /**
     * @brief Restores chunking/compression settings persisted in an existing file (APPEND).
     */
    void readChunkingConfig();

    /**
     * @brief Installs the HDF5 raw-data (chunk) cache on the datasets for read optimization.
     */
    void configureReadCache();

    //==========================================================================
    // Configuration API
    //==========================================================================

    /**
     * @brief Sets a usage hint to optimize chunking for new files (in WRITE mode).
     * @param hint A string hint, e.g., "time_series", "bulk_write", "interactive".
     */
    void setChunkingHint(const std::string& hint);

     /**
     * @brief Sets the GZIP compression level for new datasets.
     * @param level An integer from 0 (no compression) to 9 (max compression).
     */
    void setCompressionLevel(int level);

    /**
     * @brief Disables compression for new datasets.
     */
    void disableCompression();

    //==========================================================================
    // Statistics and Debugging
    //==========================================================================

    /**
     * @brief Retrieves statistics about chunking performance.
     * @return A ChunkingStats struct.
     */
    ChunkingStats getChunkingStats() const;

    /**
     * @brief Prints chunking statistics to standard output.
     */
    void printChunkingStats() const ;



public:
    /**
     * @enum OpenMode
     * @brief Defines how the PanzerDB file should be opened.
     */
    enum class OpenMode { WRITE, READ, APPEND };

    /**
     * @enum DataType
     * @brief Internal enumeration for data types, stored in the index flags.
     */
    enum class DataType : uint64_t {
        FLOAT64 = 0,
        INT32 = 1,
        COMPLEX128 = 2,
        STRING = 3,         // scalar string fit in ONE 512B slot (count == 1)
        LIST_OF_STRINGS = 4,
        STRING_CHUNKED = 5, // scalar string stored across `count` >= 2 slots,
                            // each <= STRING_MAX_LEN-1 bytes; reader concatenates.
                            // Swallowed a previously-overflowing scalar without
                            // using a variable-length (vlen) type -> stays SWMR-safe.
        UNKNOWN = 99
    };

    /**
     * @brief Returns the data type stored in a leaf's `flags` field.
     */
    static DataType leafDataType(const Leaf& leaf) {
        return static_cast<DataType>(leaf.flags >> 4);
    }

    /**
     * @brief Raw block a value lives in: 0 = the block of its data type,
     *        1 = the time-base block (data_time_f64, v4 only),
     *        2 = the per-step-scalar block (data_scalar_*, v5 only).
     */
    enum RawBlock : uint8_t { RAW_BLOCK_TYPE = 0, RAW_BLOCK_TIME = 1, RAW_BLOCK_SCALAR = 2 };

    /**
     * @brief Handle of the raw dataset holding a value of type `dtype` in block
     *        `block`. Since v4 a FLOAT64 value can sit in either block, so a type
     *        alone no longer identifies the dataset: every read must go through here.
     * @return The dataset handle, or -1 when the block does not exist in this file
     *         (a v3 file has no time block, a v4 file no scalar block, and a leaf
     *         should not point at one in either case).
     */
    hid_t rawDatasetFor(DataType dtype, uint8_t block) const {
        if (block == RAW_BLOCK_TIME) return data_dset_time;
        if (block == RAW_BLOCK_SCALAR) {
            switch (dtype) {
                case DataType::FLOAT64:    return data_dset_scalar_f64;
                case DataType::INT32:      return data_dset_scalar_i32;
                case DataType::COMPLEX128: return data_dset_scalar_c128;
                default:                   return -1;  // strings stay in the type block
            }
        }
        switch (dtype) {
            case DataType::FLOAT64:         return data_dset_f64;
            case DataType::INT32:           return data_dset_i32;
            case DataType::COMPLEX128:      return data_dset_c128;
            case DataType::STRING:
            case DataType::LIST_OF_STRINGS:
            case DataType::STRING_CHUNKED:  return data_dset_str;
            default:                        return -1;
        }
    }
    hid_t rawDatasetFor(const Leaf& leaf) const {
        return rawDatasetFor(leafDataType(leaf), leaf.block);
    }

    /**
     * @brief Materialised extent (element count) of a raw dataset, 0 if not open.
     *
     * The dangling-row guardrail in getLeaves() compares a DATA row's
     * offset+count against this, so it must be the extent of the block the row
     * actually addresses -- not of the dataset of its type.
     */
    uint64_t rawExtentFor(hid_t dset_id) const;

    /**
     * @brief Release every HDF5 handle this engine holds, without committing.
     *
     * A constructor that throws never runs a destructor, so an open refused for
     * some reason of its own has to hand back what it already opened -- a file
     * left registered read-only makes every later open of it fail with
     * "file is already open for read-only".
     */
    void abandonOpenHandles();

    /**
     * @brief True for leaves storing a scalar string (compact or chunked).
     *
     * The shape is the authoritative distinction between a scalar string and a
     * list of strings: scalar nodes have an empty shape, list nodes have rank 1.
     */
    static bool isStringScalarLeaf(const Leaf& leaf) {
        const DataType dt = leafDataType(leaf);
        return leaf.ndim == 0 &&
               (dt == DataType::STRING ||
                dt == DataType::LIST_OF_STRINGS ||
                dt == DataType::STRING_CHUNKED);
    }

    /**
     * @brief Constructs a PanzerDB instance to manage an HDF5 file.
     * @param filename The path to the HDF5 file.
     * @param mode The mode in which to open the file (WRITE, READ, APPEND).
     * @param preserve_empty_nodes If true, metadata for empty nodes is preserved.
     */
    PanzerDB(const std::string& filename, OpenMode mode, bool preserve_empty_nodes = false);

     /**
     * @brief Constructs a PanzerDB instance within an existing HDF5 group.
     * @param loc_id The HDF5 identifier of the parent group.
     * @param mode The mode for operations within the group (WRITE, READ, APPEND).
     * @param preserve_empty_nodes If true, metadata for empty nodes is preserved.
     * @param close_loc_id_on_exit If true, PanzerDB will call H5Gclose on loc_id upon destruction.
     */
    PanzerDB(hid_t loc_id, OpenMode mode, bool preserve_empty_nodes = false, bool close_loc_id_on_exit = false);

    // Disable copy to prevent accidental closure of HDF5 handles by temporary copies
    PanzerDB(const PanzerDB&) = delete;
    PanzerDB& operator=(const PanzerDB&) = delete;

    /**
      * @brief Destructor. Flushes any remaining data and closes the file.
      */
    ~PanzerDB();


    /**
      * @brief Gets the current open mode of the database.
      * @return The current OpenMode (READ, WRITE, or APPEND).
      */
    OpenMode getOpenMode() const { return mode; }

    /**
     * @brief Sets how many flush() operations the SWMR commit barrier spans (N >= 1).
     *
     * By default (N = 1, and with PANZER_FLUSH_EVERY unset) every flush() ends with
     * a global H5Fflush commit barrier. With N > 1 the barrier fires only on every
     * N-th flush (and always on close()), so an in-flight batch of slices is NOT
     * visible to concurrent SWMR readers until the batch completes — the visibility
     * delay is bounded to N slices. close() forces the final barrier regardless of
     * N, so a cleanly closed file always carries its complete content.
     */
    void setSWMRFlushEvery(size_t n) { swmr_flush_every = n < 1 ? 1 : n; }
    size_t swmrFlushEvery() const { return swmr_flush_every; }



    //==========================================================================
    // Write API - Array of Structures
    //==========================================================================

    /**
     * @brief Begins a new statically-sized Array of Structures (AoS) level.
     * @param name The name of the AoS.
     * @param size The fixed number of elements in the array.
     */
    void beginArray(const std::string& name, size_t size);

     /**
     * @brief Begins a new dynamically-sized (time-evolving) Array of Structures (AoS) level.
     * @param name The name of the AoS.
     * @param timebase The name of the dataset that serves as the time coordinate for this AoS.
     */
    void beginArray(const std::string& name, const std::string& timebase);

    /**
     * @brief Enters a caller-constructed AoS level (full control over the ArrayLevel fields).
     * @param level The level descriptor to push (name, size, dynamic flag, time base, index).
     * @note Registers a meta-node in the index table unless it already exists (APPEND/READ),
     *       updates path_prefix and pushes the level on the AoS stack.
     */
     void beginArray(ArrayLevel& level);

    /**
     * @brief Moves to the next element of the current AoS level.
     * @note Advances current_index of the stack top by one; a no-op when no AoS is open.
     */
     void incrementArrayIndex();

    /**
     * @brief Jumps to a specific element of the current AoS level.
     * @param new_index The element index to set on the stack top.
     * @note No-op when no AoS is open.
     */
     void setCurrentArrayIndex(size_t new_index);

    /**
     * @brief Checks if the current write position is inside a dynamic AoS.
     * @param timebase If inside a dynamic AoS, this string is filled with the name of the timebase.
     * @return True if inside a dynamic AoS, false otherwise.
     */
    bool isInsideDynamicAOS(std::string* timebase) const;

    /**
     * @brief Exits the current AoS level, restoring the path prefix and counts.
     * @note Symmetric to beginArray(). When leaving a dynamic AoS, the corresponding
     *       dynamic-level state is cleared and caches that depend on the stack are
     *       invalidated.
     */
    void endArray();

     /**
     * @brief Gets the current depth of the AoS stack.
     * @return The number of active `beginArray` calls.
     */
    size_t getArrayStackSize() const { return array_stack.size(); }

    /**
     * @brief Synchronizes the PanzerDB array stack with the provided indices
     * This method rebuilds the internal state (array_stack) to exactly match
     * the AoS indices in the AL context.
     * 
     * @param aos_names Names of the AoS in hierarchical order (e.g., ["flux_loop", "channel"])
     * @param indices Current indices for each level (e.g., [2, 5])
     */
    void synchronizeArrayStack(const std::vector<std::string>& aos_names, 
                            const std::vector<int>& indices);

    /**
     * @brief Checks if the AoS stack is empty.
     * @return True if not inside any AoS, false otherwise.
     */
    bool isArrayStackEmpty() const { return array_stack.empty(); }

    /**
     * @brief Advances the time counter of the enclosing dynamic AoS by n_steps.
     * @param timebase_name Name of the time base (used for diagnostics).
     * @param n_steps Number of time steps to skip.
     * @pre Must be called while inside a dynamic AoS.
     * @throws std::runtime_error if not inside a dynamic AoS.
     */
    void advanceTimebase(const std::string& timebase_name, uint64_t n_steps = 1);

    //==========================================================================
    // Write API - Data
    //==========================================================================

    /**
     * @brief Writes a static (non-time-dependent) data tensor of any supported type.
     * @tparam T The element type (double, int32_t, std::complex<double>, char, const char*).
     * @param name     Name of the data node under the current path.
     * @param shape    Dimensions of the tensor (empty for a scalar).
     * @param data     Pointer to the element buffer.
     * @param count    Total number of elements.
     * @param timebase Must be empty for static data.
     * @note Appends to the in-memory buffers; physically stored on flush() or destruction.
     */
    template<typename T>
    void writeData(const std::string& name,
                   const std::vector<size_t>& shape,
                   const T* data, size_t count,
                   const std::string& timebase = "");

     /**
      * @brief Writes one or more time slices of a dynamic double-precision floating point signal.
     * @param name The name of the signal.
     * @param base_shape The shape of a single time slice.
     * @param data Pointer to the contiguous data for all slices.
     * @param n_slices The number of slices to write.
     * @param timebase The name of the associated timebase.
     */
    void writeDataSlices(const std::string& name,
                               const std::vector<size_t>& base_shape,
                               const double* data, size_t n_slices,
                               const std::string& timebase);

    /**
     * @brief Writes one or more time slices of a dynamic 32-bit integer signal.
     * @param name       Name of the signal under the current path.
     * @param base_shape Shape of a single time slice.
     * @param data       Pointer to the contiguous buffer holding all slices.
     * @param n_slices   Number of time slices to append.
     * @param timebase   Name of the associated time base (may be empty).
     * @note Time steps are numbered using aos_time_counters, preserving gaps and
     *       aligning with the enclosing dynamic AoS.
     */
     void writeDataSlices(const std::string& name,
                                const std::vector<size_t>& base_shape,
                                const int32_t* data, size_t n_slices,
                                const std::string& timebase);

    /**
     * @brief Writes one or more time slices of a dynamic complex signal.
     * @param name       Name of the signal under the current path.
     * @param base_shape Shape of a single time slice.
     * @param data       Pointer to the contiguous buffer holding all slices.
     * @param n_slices   Number of time slices to append.
     * @param timebase   Name of the associated time base (may be empty).
     */
     void writeDataSlices(const std::string& name,
                                const std::vector<size_t>& base_shape,
                                const std::complex<double>* data, size_t n_slices,
                                const std::string& timebase);

    /**
     * @brief Writes one or more time slices of a dynamic string signal.
     * @param name       Name of the signal under the current path.
     * @param base_shape Shape of a single time slice.
     * @param data       Array of null-terminated string pointers (one per slice element).
     * @param n_slices   Number of time slices to append.
     * @param timebase   Name of the associated time base (may be empty).
     */
     void writeDataSlices(const std::string& name,
                                const std::vector<size_t>& base_shape,
                                const char* const* data, size_t n_slices,
                                const std::string& timebase);

    //==========================================================================
    // Write API - Metadata
    //==========================================================================

    /**
      * @brief Writes a metadata entry for a given path.
      * @param path The base path (e.g., "profiles_1d/t_e")
      * @param value The metadata value to store
      */
    void writeMetadata(const std::string& path, const std::string& value);

    /**
     * @brief Utility to convert an instance path (e.g. "A/0/B/signal") to a schema path ("A/B/signal").
     * Removes all purely numeric path segments. Useful for retrieving shared metadata.
     */
    static std::string stripIndices(const std::string& path);

    //==========================================================================
    // Lifecycle - Terminal
    //==========================================================================

    /**
      * @brief Flushes all in-memory write buffers to the HDF5 file.
      * This makes the written data visible to other readers without closing the file.
      */
    void flush();

    /**
      * @brief Flushes all in-memory write buffers to the HDF5 file and closes all handles.
      */
    void close();

    /**
      * @brief Moves this engine onto another group id of the same file, keeping what it
      *        already holds: the decoded /index, the memoised signals, and the handles of
      *        every dataset it opened.
      * @param new_loc_id Group id the caller has just opened. The AL closes the group an
      *                   engine was opened on at the end of every read operation and
      *                   opens a new one for the next, which is what makes this needed.
      * @return true when the engine now reads through @p new_loc_id and nothing has to be
      *         re-read; false when the caller has to build another engine instead.
      * @note HDF5 object ids outlive the group they were opened through, so the dataset
      *       handles stay usable across the AL's H5Gclose — close() already relies on
      *       that when it closes them after the group is gone. Only file_id is stale.
      * @note Refuses unless it is the same file, the same /index object, and a table that
      *       has not grown since this engine decoded it. That check is made through
      *       @p new_loc_id, never through our own handles: a write elsewhere cannot
      *       update the file struct ours belongs to, and rows appended between two reads
      *       have to be seen as new rows, not as the rows already cached (the append path
      *       adds a row per time step, so growth is how any write shows up here).
      */
    bool reanchor(hid_t new_loc_id);

    /**
      * @brief Dumps the cached index table (leaves) to standard output, for debugging.
      */
    void dumpLeafIndex() const;

    //==========================================================================
    // Read API - Index
    //==========================================================================

    /**
     * @brief Retrieves the entire database index as a vector of Leaf objects.
    * The result is cached for subsequent calls. This is the primary entry point for read operations.
    * @return A constant reference to the cached vector of leaves.
    */
    const std::vector<Leaf>& getLeaves() const;

    /**
      * @brief Version of the cached leaf table (see getLeaves()).
      *
      * Bumped exactly where the previous content dies (the clear() at the start of a
      * getLeaves() rebuild), i.e. at the moment every externally held Leaf pointer or
      * path string_view becomes dangling. Consumers that cache leaves or paths
      (the read strategies' ReadIndex) stamp this value and compare it before
      using their caches; a change means "rebuild your caches first" (SWMR).
      * @return The current cache generation.
      * @note The index handoff (adoptIndexHandoff) carries this value over, so it keeps
      *       increasing across engines opened on the same file; an engine that decodes
      *       the table itself starts again at 1.
      */
    uint64_t leaf_cache_generation() const { return leaf_cache_gen; }

    /**
      * @brief Drops the cached leaf table so the next getLeaves() re-reads /index.
      * The point is the SWMR refresh: refresh the file image, invalidate here, and
      * every index consumer notices through leaf_cache_generation().
      */
    void invalidateLeafCache() const { leaves_cache_valid = false; }

    /**
      * @brief Overrides the usage-hint chunking for EVERY engine created afterwards.
      *
      * Needed to measure storage parameters (chunk sizes, compression, read cache):
      * the chunking of a new file is decided inside the constructor, so an instance
      * setter would arrive too late. init() uses this config instead of the hint
      * when one is installed.
      * @param cfg The chunking/caching configuration to use process-wide.
      */
    static void setDefaultChunkingConfig(const ChunkingConfig& cfg);

    /**
      * @brief Drops the process-wide chunking override (back to the usage hints).
      */
    static void clearDefaultChunkingConfig();

    /**
      * @brief Re-applies the leaf/chunk cache settings on an already open engine.
      * @param nbytes Chunk cache size in bytes.
      * @param nslots Number of cache slots (a prime larger than the chunk count).
      * @param w0     Cache granularity factor (0..1); 1 keeps chunks on eviction.
      */
    void setReadCache(size_t nbytes, size_t nslots, double w0);


     /**
      * @brief Gets the effective size of an Array of Structures.
      * For static AoS: max(declared size, element instances materialized in /index).
      * For dynamic AoS: max(exclusive end of the time range over data leaves, element
      * instances materialized in /index) — the instance count keeps empty elements,
      * which carry no data leaf and would otherwise size the AoS to 0.
      * @param level_name The full path to the AoS meta-node (e.g., "profiles_1d" or "profiles_1d/0/ion").
      * @return A vector containing the size of the AoS.
      */
     std::vector<size_t> getAOSShape(const std::string& level_name) const;

    /**
     * @brief Gets the next free time index of a dynamic AoS (number of slices written so far).
     * @param aos_path The full path of the dynamic AoS meta-node.
     * @return The slice counter, or 0 if the AoS is unknown.
     */
    size_t getDynamicAOSSize(const std::string& aos_path) const;

    /**
     * @brief Determines the stored data type of a node from its full path.
     * @param path The full instance path to the data node.
     * @return The matching imas::direct_access::DataType.
     * @throws ALBackendException if the path is not found in the index.
     */
    imas::direct_access::DataType getLeafType(const std::string& path);

    /**
     * @brief Checks if a given path corresponds to a dynamic Array of Structures (AoS).
     * @param aos_path The full path to the AoS meta-node (e.g., "profiles_1d").
     * @return True if the path points to a dynamic AoS, false otherwise.
     */
     bool isDynamicAOS(const std::string& aos_path) const;

    /**
     * @brief Reports whether a data signal (leaf) varies over time.
     * @details A signal is *dynamic* when it lives under a dynamic Array of Structures
     *          (the time axis comes from the AoS iteration), or — with no dynamic AoS —
     *          when it owns its own time axis, i.e. it stores more than one spatial slice
     *          (`count > ∏shape`) or appears as several rows at the same path.
     *          This mirrors the reader's own rule, which adds one implicit time dimension
     *          whenever `count > ∏shape` (cf. readDataByIndex / isTimeInLeaf).
     * @param signal_path Full instance path of the data leaf (e.g. "flux", "profiles_1d/0/ion/sig").
     * @return True if the signal is dynamic, false if it is static or the path is not found.
     */
    bool isDynamicSignal(const std::string& signal_path) const;

    /**
     * @brief Checks whether a time index falls within the time steps stored in a leaf.
     * @param leaf       The index leaf under test (must be a data leaf).
     * @param time_index The time index to test.
     * @return True if the leaf holds the requested time step.
     */
    bool isTimeInLeaf(const Leaf& leaf, int64_t time_index) const;

     /**
      * @brief Finds the index in a time base vector that is closest to a requested time.
      * @param timebase_path The full path to the 1D dataset representing the time base.
      * @param requested_time The time value to search for.
      * @param interp_mode The interpolation mode hint (see DataInterpolation).
      * @return The index of the element in the time base closest to the requested time.
      */
     int64_t getTimeIndex(const std::string& timebase_path, double requested_time, int interp_mode) const;

    /**
     * @brief Finds the time index of the nearest available slice for a data path.
     *
     * Resolves missing slices ("gaps"): if the requested index has no data,
     * returns the closest available one according to `prefer_direction`:
     * - -1: prefer the largest index <= requested (fall back to the smallest
     *      index >= requested if none below exists)
     * - +1: prefer the smallest index >= requested (fall back to the largest
     *      index <= requested if none above exists)
     * -  0: nearest in time (ties resolved to the smaller index)
     *
     * @param full_data_path Full path of the data node.
     * @param requested_idx The requested time index.
     * @param prefer_direction -1, +1 or 0 (see above).
     * @param time_basis Time basis of the dynamic structure.
     * @param requested_time The actual requested time (used for distance
     *        computation when prefer_direction == 0).
     * @return The available time index, or -1 if no data exists for the path.
     */
    int64_t nearestAvailableSliceIndex(const char* full_path, int64_t requested_idx,
                                       int64_t prefer_direction,
                                       const std::vector<double>& time_basis,
                                       double requested_time = -1.0) const;

    /**
     * @brief Does any row of the decoded table sit at `<root>/<element><suffix>`?
     *
     * This is the question nearestAvailableSliceIndex answers by probing one
     * substituted path per step of the time base. The answer is a property of the
     * table, not of the requested index, so it is settled by a lookup in
     * `dynamic_aos_tails` (built on first need, see above).
     */
    bool dynamicAosFamilyHasRows(const std::string& root, const std::string& suffix) const;

    /// (Re)builds `dynamic_aos_tails` from the decoded table and stamps it.
    void buildDynamicAosTails() const;

    //==========================================================================
    // Read API - Data Retrieval
    //==========================================================================

    /**
     * @brief Reads the entire data tensor associated with a specific Leaf.
     * @tparam T The data type to read into (e.g., double, int32_t).
     * @param leaf The Leaf object from getLeaves() representing the data to read.
     * @param out_buffer A pre-allocated buffer to store the read data.
     */
    template<typename T>
    void readTensor(const Leaf& leaf, T* out_buffer) const;

    /**
     * @brief Bulk reads `hi-lo` slots of `data_raw_str` with a **single** H5Dread,
     *        returning them dataset-order, each trimmed at its NUL terminator.
     *
     * Fast path for IReadStrategy's whole-dataset string read: instead of one
     * tiny H5Dread per time-slice leaf (~N HDF5/AFS round-trips on large files),
     * the caller computes the union range of all the leaves it needs, pulls it
     * in one shot, and scatters locally. Numeric types already have this via
     * the bulk readLeavesUnion() (union of hyperslabs in one H5Dread).
     *
     * @param lo First slot to read (inclusive), in data_raw_str's units.
     * @param hi One-past-the-last slot. hi-lo slots are read; the result has
     *           exactly hi-lo entries.
     */
    std::vector<std::string> readStringBulk(uint64_t lo, uint64_t hi) const;

     /**
     * @brief Reads a single time slice of data directly into an output buffer.
     * This is a highly optimized read that uses an HDF5 hyperslab to avoid intermediate copies.
     * @tparam T The data type.
     * @param leaf The Leaf representing the dynamic signal.
     * @param time_index The specific time index of the slice to read.
     * @param out_buffer A pre-allocated buffer to hold the slice data.
     * @return 0 on success, -1 on failure.
     */
    template<typename T>
    int readSliceDirect(const Leaf& leaf, int64_t time_index, T* out_buffer) const;

    /**
     * @brief Reads multiple leaves into a contiguous buffer using Hyperslab Union (H5S_SELECT_OR).
     *        Optimized for monotonic offsets. Falls back to sequential reads if offsets are not monotonic.
     * 
     * @param leaves Vector of leaves to read (must be sorted by desired output order, typically time)
     * @param buffer Output buffer (pre-allocated)
     * @param dtype Data type of the leaves
     * @return int 0 on success, -1 on failure
     */
    int readLeavesUnion(const std::vector<const Leaf*>& leaves, void* buffer, DataType dtype) const;

    // ── Span-table API (IMAS compliance: list elements > STRING_MAX_LEN-1) ─────

    /**
     * @brief True if leaf.row_id has span-table entries (at least one list element
     *        exceeded one 512B slot and is stored across multiple slots).
     *        For compact lists (dataset absent or row not in table) returns false.
     */
    bool isListSpanned(uint64_t row_id) const {
        if (!list_spans_loaded) loadListSpans();
        return cached_list_spans.count(row_id) > 0;
    }

    /**
     * @brief Returns the per-element span entries for a spanned list leaf.
     * @param row_id  The leaf's /index row (see Leaf::row_id).
     * @return One SpanEntry per logical element, in element_idx order.
     *         Empty vector if the leaf is not spanned (compact list or table absent).
     */
    const std::vector<SpanEntry>& getListSpans(uint64_t row_id) const {
        if (!list_spans_loaded) loadListSpans();
        auto it = cached_list_spans.find(row_id);
        if (it != cached_list_spans.end()) return it->second;
        static const std::vector<SpanEntry> empty;
        return empty;
    }

     /**
     * @brief Reads a single scalar value by its full path.
     * @tparam T The scalar type.
     * @param path The full path to the scalar node.
     * @param status Output parameter, set to 0 on success, -1 on failure.
     * @return The read scalar value.
     */
    template<typename T>
    T readScalar(const std::string& path, int *status) const {
        // O(N) scan of getLeaves() per scalar read: on 10^5-leaf files this dominated
        // the read path because getHomogeneousTime() calls it for every node read.
        // leaf_lookup (built by getLeaves()) keys paths -> leaf indices: one hash
        // lookup + one tiny H5Dread instead of the full scan.
        const auto& leaves = getLeaves(); // Ensures the lookup tables are built.
        const auto it = leaf_lookup.find(path);
        if (it == leaf_lookup.end() || it->second.empty()) {
            *status = -1;
            return static_cast<T>(-1);
        }
        const Leaf& leaf = cached_leaves[it->second.front()]; // First row at that path, as the old scan.
        if (leaf.ndim != 0 || leaf.count != 1) {
            throw ALBackendException("Leaf at path '" + path + "' is not a scalar.", LOG);
        }
        T value;
        readTensor(leaf, &value);
        *status = 0;
        return value;
    }

    /**
     * @brief Reads data at a specific time, performing interpolation if necessary.
     * @param full_data_path The full path to the data node.
     * @param time The requested time point.
     * @param time_basis The time vector to use for interpolation.
     * @param interp_mode The interpolation mode (e.g., linear, closest).
     * @param datatype The type of data to read.
     * @param ndim_out Pointer to store the number of dimensions of the output.
     * @param shape_out Array to store the shape of the output.
     * @param data_out Pointer to store the allocated output data buffer.
     * @param expect_time_dim If true, expects the data to have a time dimension.
     * @return 0 on success, -1 on failure.
     */
    int readInterpolatedData(
                          const char* full_data_path, 
                          double time,
                          const std::vector<double>& time_basis,
                          int interp_mode,
                          int datatype,
                          uint64_t* ndim_out,
                          uint64_t shape_out[6],
                          void** data_out,
                          bool expect_time_dim = true);

    /**
      * @brief Reads a whole dynamic (time-evolving) double signal into memory.
      * @param dataset_name The full path of the signal (outside an AoS instance).
      * @return A reference to the concatenated time series, or an empty vector if not
      *         found. The reference is valid until the decoded index state rebuilds
      *         (whole_signals is cleared with it): callers must consume it within the
      *         current operation, they must not keep it across operations.
      * @note Memoised for as long as the decoded index state is unchanged, because
      *       reading such a signal touches every chunk of the raw dataset when it was
      *       written slice by slice (see whole_signals). Const for that reason only:
      *       it fills a cache, it changes nothing on the file. Returns a reference
      *       (to_improve.md point 30) because a by-value copy of an N-slices-long
      *       vector on every caller dominated repeated getSlice cost at 80 000 slices.
      */
    const std::vector<double>& getWholeDynamicSignal(const std::string& dataset_name) const;



    /**
     * @brief C-style API to read double-precision data by path and time index.
     * Handles static data (time_index = -1), single time slices, and path substitution for dynamic AoS.
     * @param full_data_path The full path to the data node (e.g., "A/0/B/signal").
     * @param time_index The time index to read, or -1 for static data or to aggregate all time slices.
     * @param ndim_out Pointer to store the number of dimensions.
     * @param shape_out Array to store the output shape.
     * @param data_out Pointer to store the allocated output data buffer.
     * @return 0 on success, -1 on failure.
     */
    int readDataByIndex(
        const char* full_data_path,  // ✅ Full path: "profiles_2d/1/ion/0/state/0/z_min"
        int64_t time_index,
        uint64_t* ndim_out,
        uint64_t shape_out[6],
        double** data_out);

    /**
     * @brief C-style API to read string data by path and time index.
     * @param full_data_path Full path to the string signal (e.g. "profiles_2d/1/label").
     * @param time_index     Time index to read, or -1 for static / all-slices aggregation.
     * @param ndim_out       [out] Number of output dimensions.
     * @param shape_out      [out] Output shape (up to 6 dimensions).
     * @param data_out       [out] Newly allocated buffer of null-terminated strings (caller frees).
     * @return 0 on success, -1 on failure.
     */
     int readStringDataByIndex(
        const char* full_data_path,
        int64_t time_index,
        uint64_t* ndim_out,
        uint64_t shape_out[6],
        char** data_out);

    /**
     * @brief C-style API to read complex data by path and time index.
     * @param full_data_path Full path to the complex signal.
     * @param time_index     Time index to read, or -1 for static / all-slices aggregation.
     * @param ndim_out       [out] Number of output dimensions.
     * @param shape_out      [out] Output shape (up to 6 dimensions).
     * @param data_out       [out] Newly allocated buffer of std::complex<double> (caller frees).
     * @return 0 on success, -1 on failure.
     */
    int readComplexDataByIndex(
        const char* full_data_path,
        int64_t time_index,
        uint64_t* ndim_out,
        uint64_t shape_out[6],
        std::complex<double>** data_out);

    /**
     * @brief C-style API to read 32-bit integer data by path and time index.
     * @param full_data_path Full path to the int32 signal.
     * @param time_index     Time index to read, or -1 for static / all-slices aggregation.
     * @param ndim_out       [out] Number of output dimensions.
     * @param shape_out      [out] Output shape (up to 6 dimensions).
     * @param data_out       [out] Newly allocated buffer of int32_t (caller frees).
     * @return 0 on success, -1 on failure.
     */
      int readIntDataByIndex(
        const char* full_data_path,
        int64_t time_index,
        uint64_t* ndim_out,
        uint64_t shape_out[6],
        int32_t** data_out);

    //==========================================================================
    // Read API - Metadata
    //==========================================================================

    /**
     * @brief Reads metadata associated with a dataset instance.
     * Checks if metadata for the corresponding schema has already been read to avoid redundancy.
     * @param instance_path The full path of the data instance (e.g. "profiles_1d/0/t_e")
     * @return A map of metadata key-values found (e.g. {"units": "eV"}).
     */
    std::map<std::string, std::string> readMetadata(const std::string& instance_path);

private:
    // Current open mode (read-only; see getOpenMode()).
    OpenMode mode = OpenMode::READ;

    /**
     * @brief Re-establishes the write-time context (aos_time_counters) from the
     *        on-disk leaves after opening an existing file (APPEND/READ).
     * @note Ensures that appending continues where the previous session stopped,
     *        including gap alignment on the enclosing time base.
     */
    void restoreTimeContext();

    /**
     * @brief True if this signal path already has slices in the file (a "continuing"
     *        signal) — i.e. its file-derived time base (see restoreTimeContext) is
     *        non-zero. A freshly-created signal returns false. Used by the writer to
     *        decide whether the timebase catch-up anchor should apply: only a
     *        continuing signal can be "lagging" its timebase.
     */
    bool hasFileData(const std::string& full_path) const {
        auto it = file_time_base.find(full_path);
        return it != file_time_base.end() && it->second > 0;
    }

    // ── Span-table private helpers ────────────────────────────────────────────
    /**
     * @brief Creates /list_spans unless this engine already holds it, throwing on failure.
     * Called at a WRITE open and again by the first span that needs a table, so an APPEND
     * into a file written before the table existed cannot lose its long list elements.
     */
    void ensureListSpansDataset();
    void appendListSpan(uint64_t row_id, uint64_t element_idx,
                        uint64_t slot_offset, uint64_t slot_span);
    void flushListSpans();
    void loadListSpans() const;

    /**
     * @brief Common initialization path shared by both constructors.
     * @param mode The open mode being set up (WRITE / READ / APPEND).
     */
    void init(OpenMode mode);

    /**
     * @brief Appends one 14-column row to the index buffer (no HDF5 I/O).
     * @param full_path    Full instance path of the node (written to /paths).
     * @param parent_path  Path of the parent node (reconstructed on read; not stored).
     * @param shape        Node shape (up to 6 dimensions).
     * @param type         Data type (DataType value; M1 keeps the always-zero value in row[0]).
     * @param time_idx     First time step of the row (0 for static data).
     * @param offset       Element offset inside the raw data dataset.
     * @param count        Number of stored elements.
     * @param flags        Node kind (low 4 bits) or metadata marker.
     * @param parent_id    Row id of the enclosing AoS meta node, or PANZER_NO_PARENT_ROW.
     * @param index_value  Instance index within that parent AoS (0 if absent).
     * @param block        Raw block the offset addresses (RawBlock). Stored only in a
     *                     v4 file's packed row; ignored by the v2/legacy layouts,
     *                     which have no time-base block to point at.
     * @return The row id assigned to the appended row (stable parent-first order).
     */
    uint64_t append_index_row(const std::string& full_path, const std::string& parent_path,
                                 const std::vector<size_t>& shape, uint64_t type,
                                 uint64_t time_idx, uint64_t offset, uint64_t count, uint64_t flags,
                                 uint64_t parent_id, uint64_t index_value,
                                 uint8_t block = RAW_BLOCK_TYPE);

    /**
     * @brief v3 only: returns the /path_table id of `full_path`, appending the text
     *        to path_text_buffer and the map on first occurrence.
     * @throws ALBackendException if the path table id space (u32) is exhausted.
     */
    uint32_t intern_path(const std::string& full_path);

    /**
     * @brief v3 only: appends the buffered unique path texts to /path_table.
     * Called by flush() BEFORE the /index write (commit ordering).
     */
    void flushPathTable();

    /**
     * @brief v3 only (APPEND/READ): loads /path_table texts into path_id_map and
     *        seeds next_path_id so appended ids continue the existing table.
     */
    void loadPathTable();

    /**
     * @brief Returns the path of the enclosing dynamic AoS, or an empty string.
     */
    std::string getDynamicAOSPath() const;

    /**
     * @brief Gets the current next slice index of a dynamic AoS (aos_time_counters).
     * @param aos_path Full path of the dynamic AoS.
     * @return The counter value.
     */
    uint64_t getCurrentTimeForAOS(const std::string& aos_path);

    /**
     * @brief Advances the aos_time_counters entry of a dynamic AoS by delta.
     * @param aos_path Full path of the dynamic AoS.
     * @param delta    Number of time steps to add.
     */
    void advanceTimeForAOS(const std::string& aos_path, uint64_t delta);

    /**
     * @brief Shared implementation of writeData<T>.
     * Resolves the target raw dataset and its buffer from dtype, grows the buffer,
     * appends `count` elements, appends the 14-column index row, and bumps
     * aos_time_counters.
     */
    template<typename T>
    void writeDataImpl(const std::string& name,
                       const std::vector<size_t>& shape,
                       const T* data,
                       size_t count,
                       const std::string& timebase,
                       DataType dtype,
                       hid_t dataset_id,
                       std::vector<T>& buffer);

    /**
     * @brief Shared implementation of writeDataSlices<T>.
     * Computes the base time from aos_time_counters, appends the slices to the raw
     * dataset buffer and one index row, then advances the counters.
     */
    template<typename T>
    void writeDataSlicesImpl(const std::string& name,
                             const std::vector<size_t>& base_shape,
                             const T* data,
                             size_t n_slices,
                             const std::string& timebase,
                             DataType dtype,
                             hid_t dataset_id,
                             std::vector<T>& buffer);

};

// Declarations of explicit specializations OUTSIDE the class
template<>
void PanzerDB::writeData<double>(const std::string& name,
                       const std::vector<size_t>& shape,
                       const double* data, size_t count,
                       const std::string& timebase);

template<>
void PanzerDB::writeData<int32_t>(const std::string& name,
                     const std::vector<size_t>& shape,
                     const int32_t* data, size_t count,
                     const std::string& timebase);

template<>
void PanzerDB::writeData<std::complex<double>>(const std::string& name,
                     const std::vector<size_t>& shape,
                     const std::complex<double>* data, size_t count,
                     const std::string& timebase);

template<>
void PanzerDB::writeData<char>(const std::string& name,
                     const std::vector<size_t>& shape,
                     const char* data,  
                     size_t count,
                     const std::string& timebase);

template<>
void PanzerDB::writeData<const char*>(const std::string& name,
                     const std::vector<size_t>& shape,
                     const char* const* data,
                     size_t count,
                     const std::string& timebase);
