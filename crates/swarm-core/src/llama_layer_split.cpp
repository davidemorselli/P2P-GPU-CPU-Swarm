// Standalone split-layer inference helper for GPU-Swarm.
//
// Executes a contiguous range of transformer layers [start_layer..=end_layer]
// against a local GGUF model using libllama.so's eval callback (`cb_eval`):
//   - If `start_layer == 0` and `end_layer < total_layers - 1`:
//       runs prompt prefill through layer `end_layer`, captures the exact FP32
//       `l_out-<end_layer>` hidden-state tensor, stops early, and emits a
//       self-contained `GSL1` binary envelope.
//   - If `start_layer > 0` and `end_layer < total_layers - 1`:
//       reads the incoming `GSL1` envelope, injects the FP32 tensor into
//       `l_out-<start_layer - 1>`, computes layers `start_layer..=end_layer`,
//       captures `l_out-<end_layer>`, stops early, and emits the updated `GSL1`
//       envelope.
//   - If `end_layer + 1 >= total_layers`:
//       if `start_layer > 0`, reads the incoming `GSL1` envelope and injects
//       `l_out-<start_layer - 1>` on prefill; completes the final layers +
//       norm + output head, samples up to `max_tokens`, and emits clean UTF-8 text.
//
// Modes:
//   1. One-shot CLI (default):
//        llama-layer-split --model <gguf> --in <file> [--out <file>]
//            --start-layer <i32> --end-layer <i32> [--ngl <i32>] [--threads <i32>]
//            [--ctx <i32>] [--max-tokens <i32>]
//   2. Persistent warm worker (`--serve`):
//        Loads the GGUF model & context ONCE into RAM/VRAM and loops reading framed
//        binary requests from stdin:
//          [u32 start_layer][u32 end_layer][u32 max_tokens][u32 payload_len][payload_bytes]
//        and writing framed binary responses to stdout:
//          [u8 ok][u64 compute_ms][u32 out_len][out_bytes]
//        clearing the KV cache between requests via `llama_memory_clear`.
//
// Build (against existing llama.cpp build/bin/libllama*.so):
//   g++ -O2 -std=c++17 -Wno-deprecated-declarations \
//       -I<llama.cpp>/include -I<llama.cpp>/ggml/include \
//       llama_layer_split.cpp \
//       -L<llama.cpp>/build/bin -lllama -lggml -lggml-base \
//       -Wl,-rpath,'$ORIGIN' \
//       -o <llama.cpp>/build/bin/llama-layer-split

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr uint8_t kMagicV1[4] = {'G', 'S', 'L', '1'}; // legacy FP32 activations
constexpr uint8_t kMagicV2[4] = {'G', 'S', 'L', '2'}; // compressed FP16 activations
constexpr size_t kMaxPayloadBytes = 64u * 1024u * 1024u; // 64 MiB DoS cap

struct Envelope {
    uint32_t start_layer = 0;
    uint32_t end_layer = 0;
    uint32_t total_layers = 0;
    uint32_t n_tokens = 0;
    uint32_t n_embd = 0;
    uint32_t max_new_tokens = 64;
    std::string prompt;
    std::vector<float> activation; // size == n_tokens * n_embd
};

static void write_u32_le(std::vector<uint8_t> & buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

static bool read_u32_le(const std::vector<uint8_t> & buf, size_t & off, uint32_t & out) {
    if (off + 4 > buf.size()) {
        return false;
    }
    out = static_cast<uint32_t>(buf[off]) |
          (static_cast<uint32_t>(buf[off + 1]) << 8) |
          (static_cast<uint32_t>(buf[off + 2]) << 16) |
          (static_cast<uint32_t>(buf[off + 3]) << 24);
    off += 4;
    return true;
}

static bool read_exact_stdin(void * dst, size_t nbytes) {
    if (nbytes == 0) {
        return true;
    }
    size_t got = std::fread(dst, 1, nbytes, stdin);
    return got == nbytes;
}

static bool write_exact_stdout(const void * src, size_t nbytes) {
    if (nbytes == 0) {
        return true;
    }
    size_t put = std::fwrite(src, 1, nbytes, stdout);
    return put == nbytes;
}

static bool read_frame_u32_le(uint32_t & out) {
    uint8_t b[4];
    if (!read_exact_stdin(b, 4)) {
        return false;
    }
    out = static_cast<uint32_t>(b[0]) |
          (static_cast<uint32_t>(b[1]) << 8) |
          (static_cast<uint32_t>(b[2]) << 16) |
          (static_cast<uint32_t>(b[3]) << 24);
    return true;
}

static bool write_frame_response(uint8_t ok, uint64_t compute_ms, const void * data, uint32_t len) {
    uint8_t hdr[13];
    hdr[0] = ok;
    for (int i = 0; i < 8; ++i) {
        hdr[1 + i] = static_cast<uint8_t>((compute_ms >> (8 * i)) & 0xFFu);
    }
    for (int i = 0; i < 4; ++i) {
        hdr[9 + i] = static_cast<uint8_t>((len >> (8 * i)) & 0xFFu);
    }
    if (!write_exact_stdout(hdr, sizeof(hdr))) {
        return false;
    }
    if (len > 0 && !write_exact_stdout(data, len)) {
        return false;
    }
    return std::fflush(stdout) == 0;
}

static bool is_envelope(const std::vector<uint8_t> & buf) {
    return buf.size() >= 32 &&
           (std::memcmp(buf.data(), kMagicV2, 4) == 0 ||
            std::memcmp(buf.data(), kMagicV1, 4) == 0);
}

static bool decode_envelope(const std::vector<uint8_t> & buf, Envelope & env, std::string & err) {
    if (!is_envelope(buf)) {
        err = "input buffer is missing GSL1/GSL2 magic header";
        return false;
    }
    const bool is_fp16 = (std::memcmp(buf.data(), kMagicV2, 4) == 0);
    size_t off = 4;
    uint32_t prompt_len = 0;
    if (!read_u32_le(buf, off, env.start_layer) ||
        !read_u32_le(buf, off, env.end_layer) ||
        !read_u32_le(buf, off, env.total_layers) ||
        !read_u32_le(buf, off, env.n_tokens) ||
        !read_u32_le(buf, off, env.n_embd) ||
        !read_u32_le(buf, off, prompt_len) ||
        !read_u32_le(buf, off, env.max_new_tokens)) {
        err = "truncated GSL header";
        return false;
    }
    if (off + prompt_len > buf.size()) {
        err = "truncated GSL prompt bytes";
        return false;
    }
    env.prompt.assign(reinterpret_cast<const char *>(buf.data() + off), prompt_len);
    off += prompt_len;

    const size_t elem_size = is_fp16 ? sizeof(ggml_fp16_t) : sizeof(float);
    if (env.n_tokens > 0 && env.n_embd > 0 &&
        static_cast<size_t>(env.n_tokens) > (kMaxPayloadBytes / elem_size) / static_cast<size_t>(env.n_embd)) {
        err = "GSL activation dimensions overflow or exceed 64 MiB limit";
        return false;
    }
    const size_t n_floats = static_cast<size_t>(env.n_tokens) * static_cast<size_t>(env.n_embd);
    if (is_fp16) {
        const size_t act_bytes = n_floats * sizeof(ggml_fp16_t);
        if (off + act_bytes > buf.size()) {
            err = "truncated GSL2 FP16 activation tensor";
            return false;
        }
        env.activation.resize(n_floats);
        if (n_floats > 0) {
            std::vector<ggml_fp16_t> fp16_buf(n_floats);
            std::memcpy(fp16_buf.data(), buf.data() + off, act_bytes);
            ggml_fp16_to_fp32_row(fp16_buf.data(), env.activation.data(), static_cast<int64_t>(n_floats));
        }
    } else {
        const size_t act_bytes = n_floats * sizeof(float);
        if (off + act_bytes > buf.size()) {
            err = "truncated GSL1 FP32 activation tensor";
            return false;
        }
        env.activation.resize(n_floats);
        if (act_bytes > 0) {
            std::memcpy(env.activation.data(), buf.data() + off, act_bytes);
        }
    }
    return true;
}

static std::vector<uint8_t> encode_envelope(const Envelope & env) {
    std::vector<uint8_t> buf;
    const size_t n_floats = env.activation.size();
    const size_t act_bytes = n_floats * sizeof(ggml_fp16_t);
    buf.reserve(32 + env.prompt.size() + act_bytes);
    buf.insert(buf.end(), kMagicV2, kMagicV2 + 4);
    write_u32_le(buf, env.start_layer);
    write_u32_le(buf, env.end_layer);
    write_u32_le(buf, env.total_layers);
    write_u32_le(buf, env.n_tokens);
    write_u32_le(buf, env.n_embd);
    write_u32_le(buf, static_cast<uint32_t>(env.prompt.size()));
    write_u32_le(buf, env.max_new_tokens);
    buf.insert(buf.end(), env.prompt.begin(), env.prompt.end());
    if (n_floats > 0) {
        std::vector<ggml_fp16_t> fp16_buf(n_floats);
        ggml_fp32_to_fp16_row(env.activation.data(), fp16_buf.data(), static_cast<int64_t>(n_floats));
        const auto * raw = reinterpret_cast<const uint8_t *>(fp16_buf.data());
        buf.insert(buf.end(), raw, raw + act_bytes);
    }
    return buf;
}

static bool read_all_bytes(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    return true;
}

static bool write_all_bytes(const std::string & path, const void * data, size_t nbytes) {
    if (path.empty()) {
        std::cout.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(nbytes));
        std::cout.flush();
        return static_cast<bool>(std::cout);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return false;
    }
    ofs.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(nbytes));
    ofs.flush();
    return static_cast<bool>(ofs);
}

struct EvalState {
    bool do_inject = false;
    std::string inject_name;
    std::vector<float> inject_data;
    bool inject_done = false;
    bool inject_failed = false;
    std::string inject_err;

    bool do_extract = false;
    std::string extract_name;
    std::vector<float> extract_data;
    uint32_t extract_n_embd = 0;
    uint32_t extract_n_tokens = 0;
    bool extract_done = false;
    bool extract_failed = false;
    std::string extract_err;
};

static bool eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<EvalState *>(user_data);
    if (!st || !t || !t->name) {
        return false;
    }

    if (ask) {
        if (st->do_inject && !st->inject_done && st->inject_name == t->name) {
            return true;
        }
        if (st->do_extract && !st->extract_done && st->extract_name == t->name) {
            return true;
        }
        return false;
    }

    // ask == false: tensor `t` has just finished computing and backend is synchronized.
    if (st->do_inject && !st->inject_done && st->inject_name == t->name) {
        const size_t ne = static_cast<size_t>(ggml_nelements(t));
        if (t->type != GGML_TYPE_F32) {
            st->inject_failed = true;
            st->inject_err = std::string("expected F32 tensor for ") + t->name;
            return false;
        }
        if (ne != st->inject_data.size()) {
            st->inject_failed = true;
            st->inject_err = std::string("tensor size mismatch at ") + t->name +
                             ": got " + std::to_string(ne) +
                             ", expected " + std::to_string(st->inject_data.size());
            return false;
        }
        ggml_backend_tensor_set(t, st->inject_data.data(), 0, ne * sizeof(float));
        st->inject_done = true;
        return true; // continue executing layers start_layer..end_layer
    }

    if (st->do_extract && !st->extract_done && st->extract_name == t->name) {
        const size_t ne = static_cast<size_t>(ggml_nelements(t));
        if (t->type != GGML_TYPE_F32) {
            st->extract_failed = true;
            st->extract_err = std::string("expected F32 tensor for ") + t->name;
            return false;
        }
        st->extract_data.resize(ne);
        ggml_backend_tensor_get(t, st->extract_data.data(), 0, ne * sizeof(float));
        st->extract_n_embd = static_cast<uint32_t>(t->ne[0]);
        st->extract_n_tokens = static_cast<uint32_t>(t->ne[1]);
        st->extract_done = true;
        return false; // stop graph compute early right after end_layer
    }

    return true;
}

static std::vector<llama_token> tokenize_prompt(
    const llama_vocab * vocab,
    const std::string & text,
    bool add_bos
) {
    const int32_t n_est = -llama_tokenize(
        vocab,
        text.c_str(),
        static_cast<int32_t>(text.size()),
        nullptr,
        0,
        add_bos,
        true
    );
    if (n_est <= 0) {
        return {};
    }
    std::vector<llama_token> tokens(static_cast<size_t>(n_est));
    const int32_t n_tok = llama_tokenize(
        vocab,
        text.c_str(),
        static_cast<int32_t>(text.size()),
        tokens.data(),
        n_est,
        add_bos,
        true
    );
    if (n_tok < 0) {
        return {};
    }
    tokens.resize(static_cast<size_t>(n_tok));
    return tokens;
}

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

static bool quiet_progress(float, void *) {
    return true;
}

static bool execute_one_request(
    llama_model * model,
    llama_context * ctx,
    EvalState & ev,
    int32_t total_layers,
    int32_t n_embd,
    uint32_t n_batch,
    const std::vector<uint8_t> & in_bytes,
    int32_t raw_start_layer,
    int32_t raw_end_layer,
    int32_t raw_max_tokens,
    bool no_clear,
    bool & session_active,
    std::vector<uint8_t> & out_bytes,
    std::string & err
) {
    out_bytes.clear();
    ev = EvalState{};

    const int32_t start_layer = std::max(0, raw_start_layer);
    const int32_t end_layer = (raw_end_layer < 0)
        ? (total_layers - 1)
        : std::min(raw_end_layer, total_layers - 1);

    if (start_layer > end_layer) {
        err = "Invalid layer range: " + std::to_string(start_layer) + ".." + std::to_string(end_layer);
        return false;
    }

    const bool is_final_hop = (end_layer + 1 >= total_layers);
    const bool has_prev_envelope = is_envelope(in_bytes);
    // `raw_max_tokens == 0` signals a persistent-KV single-step decode request.
    const bool is_decode_step = (raw_max_tokens == 0);

    Envelope in_env;
    std::string prompt;
    int32_t max_tokens = raw_max_tokens;
    if (has_prev_envelope) {
        if (!decode_envelope(in_bytes, in_env, err)) {
            err = "Invalid GSL1/GSL2 input: " + err;
            return false;
        }
        prompt = in_env.prompt;
        if (!is_decode_step && max_tokens <= 0 && in_env.max_new_tokens > 0) {
            max_tokens = static_cast<int32_t>(in_env.max_new_tokens);
        }
    } else {
        prompt.assign(reinterpret_cast<const char *>(in_bytes.data()), in_bytes.size());
    }
    if (!is_decode_step && max_tokens <= 0) {
        max_tokens = 64;
    }

    if (start_layer > 0) {
        if (!has_prev_envelope) {
            err = "start_layer=" + std::to_string(start_layer) + " requires GSL1/GSL2 hidden-state input";
            return false;
        }
        ev.do_inject = true;
        ev.inject_name = "l_out-" + std::to_string(start_layer - 1);
        ev.inject_data = std::move(in_env.activation);
    }
    if (!is_final_hop) {
        ev.do_extract = true;
        ev.extract_name = "l_out-" + std::to_string(end_layer);
    }

    // Clear KV cache for fresh prompts so warm requests never bleed state from prior prompts.
    // Keep KV alive when `is_decode_step` (max_tokens == 0) or `--no-clear` is set.
    const bool keep_kv = is_decode_step || no_clear;
    if (!keep_kv) {
        llama_memory_clear(llama_get_memory(ctx), true);
        session_active = false;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = !session_active;
    std::vector<llama_token> tokens = tokenize_prompt(vocab, prompt, add_bos);
    if (tokens.empty()) {
        err = "Tokenization produced 0 tokens";
        return false;
    }

    // Ensure the prompt fits in n_batch so prefill executes as one contiguous eval pass
    // where `l_out-<k>` has shape [n_embd, n_tokens].
    if (tokens.size() > n_batch) {
        tokens.resize(n_batch);
    }

    llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));
    // Only skip earlier layers `0..start-1` when we won't run a subsequent local
    // multi-token decode loop (i.e. non-final hops or single-step distributed decode).
    const bool use_skip_before = ev.do_inject && !ev.inject_name.empty() &&
                                 (!is_final_hop || is_decode_step || max_tokens <= 1);
    if (use_skip_before) {
        setenv("LLAMA_SPLIT_SKIP_BEFORE", ev.inject_name.c_str(), 1);
    }
    const int32_t rc = llama_decode(ctx, batch);
    if (use_skip_before) {
        unsetenv("LLAMA_SPLIT_SKIP_BEFORE");
    }
    if (ev.inject_failed) {
        err = "Injection failed: " + ev.inject_err;
        return false;
    }
    if (ev.extract_failed) {
        err = "Extraction failed: " + ev.extract_err;
        return false;
    }
    if (!ev.do_extract && rc != 0) {
        err = "llama_decode failed with code " + std::to_string(rc);
        return false;
    }
    if (ev.do_inject && !ev.inject_done) {
        err = "Tensor " + ev.inject_name + " was not encountered during decode";
        return false;
    }
    session_active = true;

    if (!is_final_hop) {
        if (!ev.extract_done) {
            err = "Failed to capture tensor " + ev.extract_name;
            return false;
        }
        Envelope out_env;
        out_env.start_layer = static_cast<uint32_t>(start_layer);
        out_env.end_layer = static_cast<uint32_t>(end_layer);
        out_env.total_layers = static_cast<uint32_t>(total_layers);
        out_env.n_tokens = ev.extract_n_tokens;
        out_env.n_embd = ev.extract_n_embd > 0 ? ev.extract_n_embd : static_cast<uint32_t>(n_embd);
        out_env.max_new_tokens = is_decode_step ? 0u : static_cast<uint32_t>(max_tokens);
        out_env.prompt = prompt;
        out_env.activation = std::move(ev.extract_data);
        out_bytes = encode_envelope(out_env);
        return true;
    }

    // Final hop: disable injection for subsequent decode steps and sample tokens.
    ev.do_inject = false;
    ev.do_extract = false;

    llama_sampler * smpl = llama_sampler_init_greedy();
    std::string output_text;

    if (is_decode_step) {
        // Sample exactly 1 next token without advancing KV cache locally;
        // the caller will feed the returned token back across the distributed pipeline.
        const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        if (!llama_vocab_is_eog(vocab, tok)) {
            char piece[256];
            const int32_t n = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
            if (n > 0) {
                output_text.append(piece, static_cast<size_t>(n));
            }
        }
        llama_sampler_free(smpl);
        out_bytes.assign(output_text.begin(), output_text.end());
        return true;
    }

    for (int32_t step = 0; step < max_tokens; ++step) {
        const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }
        char piece[256];
        const int32_t n = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
        if (n > 0) {
            output_text.append(piece, static_cast<size_t>(n));
        }
        if (step + 1 < max_tokens) {
            llama_token next_tok = tok;
            llama_batch next_batch = llama_batch_get_one(&next_tok, 1);
            if (llama_decode(ctx, next_batch) != 0) {
                break;
            }
        }
    }

    llama_sampler_free(smpl);
    out_bytes.assign(output_text.begin(), output_text.end());
    return true;
}

struct Args {
    std::string model_path;
    std::string in_path;
    std::string out_path;
    int32_t start_layer = 0;
    int32_t end_layer = -1;
    int32_t ngl = 0;
    int32_t threads = 4;
    int32_t ctx_size = 2048;
    int32_t max_tokens = 64;
    bool serve = false;
    bool no_clear = false;
};

static bool parse_args(int argc, char ** argv, Args & args) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](std::string & dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        std::string v;
        if (a == "--serve") args.serve = true;
        else if (a == "--no-clear") args.no_clear = true;
        else if (a == "--model" && next(v)) args.model_path = v;
        else if (a == "--in" && next(v)) args.in_path = v;
        else if (a == "--out" && next(v)) args.out_path = v;
        else if (a == "--start-layer" && next(v)) args.start_layer = std::stoi(v);
        else if (a == "--end-layer" && next(v)) args.end_layer = std::stoi(v);
        else if (a == "--ngl" && next(v)) args.ngl = std::stoi(v);
        else if (a == "--threads" && next(v)) args.threads = std::max(1, std::stoi(v));
        else if (a == "--ctx" && next(v)) args.ctx_size = std::max(128, std::stoi(v));
        else if (a == "--max-tokens" && next(v)) args.max_tokens = std::max(1, std::stoi(v));
        else {
            std::cerr << "Unknown or incomplete argument: " << a << "\n";
            return false;
        }
    }
    if (args.model_path.empty()) {
        return false;
    }
    return args.serve || !args.in_path.empty();
}

} // namespace

int main(int argc, char ** argv) {
    Args args;
    if (!parse_args(argc, argv, args)) {
        std::cerr << "Usage:\n"
                     "  One-shot: llama-layer-split --model <gguf> --in <file> [--out <file>] "
                     "--start-layer <i32> --end-layer <i32> [--ngl <i32>] [--threads <i32>] "
                     "[--ctx <i32>] [--max-tokens <i32>]\n"
                     "  Serve:    llama-layer-split --serve --model <gguf> "
                     "[--ngl <i32>] [--threads <i32>] [--ctx <i32>]\n";
        return 2;
    }

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    // Hint libllama's loader to skip prefetching/faulting inactive layers when running
    // a partial slice in one-shot mode (leaves normal llama.cpp behavior untouched).
    if (!args.serve && args.end_layer >= 0 && args.start_layer >= 0 && args.start_layer <= args.end_layer) {
        setenv("LLAMA_SPLIT_START", std::to_string(args.start_layer).c_str(), 0);
        setenv("LLAMA_SPLIT_END", std::to_string(args.end_layer).c_str(), 0);
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = args.ngl;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
    mparams.check_tensors = false;
    mparams.use_extra_bufts = false; // avoid repacking unused layers into heap RAM
    mparams.progress_callback = quiet_progress;

    llama_model * model = llama_model_load_from_file(args.model_path.c_str(), mparams);
    if (!model) {
        std::cerr << "Failed to load GGUF model: " << args.model_path << "\n";
        llama_backend_free();
        return 4;
    }

    const int32_t total_layers = llama_model_n_layer(model);
    const int32_t n_embd = llama_model_n_embd(model);
    if (total_layers <= 0) {
        std::cerr << "Model reports 0 layers\n";
        llama_model_free(model);
        llama_backend_free();
        return 5;
    }

    EvalState ev;
    const uint32_t n_batch = static_cast<uint32_t>(std::min(args.ctx_size, 512));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(args.ctx_size);
    cparams.n_batch = n_batch;
    cparams.n_threads = args.threads;
    cparams.n_threads_batch = args.threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.type_k = GGML_TYPE_F16;
    cparams.type_v = GGML_TYPE_F16;
    cparams.cb_eval = eval_callback;
    cparams.cb_eval_user_data = &ev;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::cerr << "Failed to create llama_context\n";
        llama_model_free(model);
        llama_backend_free();
        return 9;
    }

    int exit_code = 0;
    bool session_active = false;

    if (args.serve) {
        std::vector<uint8_t> payload;
        std::vector<uint8_t> out_bytes;
        std::string err;

        while (true) {
            uint32_t start_layer = 0;
            uint32_t end_layer = 0;
            uint32_t max_tokens = 0;
            uint32_t payload_len = 0;

            if (!read_frame_u32_le(start_layer)) {
                break; // clean EOF
            }
            if (!read_frame_u32_le(end_layer) ||
                !read_frame_u32_le(max_tokens) ||
                !read_frame_u32_le(payload_len)) {
                std::cerr << "Truncated request header in --serve mode\n";
                exit_code = 20;
                break;
            }
            if (payload_len > kMaxPayloadBytes) {
                std::cerr << "Request payload exceeds 64 MiB limit in --serve mode\n";
                exit_code = 24;
                break;
            }
            payload.resize(payload_len);
            if (!read_exact_stdin(payload.data(), payload_len)) {
                std::cerr << "Truncated request payload in --serve mode\n";
                exit_code = 21;
                break;
            }

            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = execute_one_request(
                model,
                ctx,
                ev,
                total_layers,
                n_embd,
                n_batch,
                payload,
                static_cast<int32_t>(start_layer),
                static_cast<int32_t>(end_layer),
                static_cast<int32_t>(max_tokens),
                args.no_clear,
                session_active,
                out_bytes,
                err
            );
            const auto ms = std::max<uint64_t>(
                1,
                static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0
                    ).count()
                )
            );

            if (ok) {
                if (!write_frame_response(1, ms, out_bytes.data(), static_cast<uint32_t>(out_bytes.size()))) {
                    exit_code = 22;
                    break;
                }
            } else {
                if (!write_frame_response(0, ms, err.data(), static_cast<uint32_t>(err.size()))) {
                    exit_code = 23;
                    break;
                }
            }
        }
    } else {
        std::vector<uint8_t> in_bytes;
        if (!read_all_bytes(args.in_path, in_bytes)) {
            std::cerr << "Failed to read input file: " << args.in_path << "\n";
            exit_code = 3;
        } else {
            std::vector<uint8_t> out_bytes;
            std::string err;
            if (!execute_one_request(
                    model,
                    ctx,
                    ev,
                    total_layers,
                    n_embd,
                    n_batch,
                    in_bytes,
                    args.start_layer,
                    args.end_layer,
                    args.max_tokens,
                    args.no_clear,
                    session_active,
                    out_bytes,
                    err
                )) {
                std::cerr << err << "\n";
                exit_code = 11;
            } else if (!write_all_bytes(args.out_path, out_bytes.data(), out_bytes.size())) {
                std::cerr << "Failed to write output\n";
                exit_code = 16;
            }
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return exit_code;
}
