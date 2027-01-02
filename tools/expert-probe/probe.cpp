// Score records and/or measure how much each expert contributes (REAP: router weight x output norm).
// probe MODEL PLE RECORDS CANDIDATES OUT [--reap FILE] [--mask FILE] [--batch N]
// RECORDS: records split by 0x1e, fields by 0x1f: group, prompt, scored text (may be empty).
// CANDIDATES: one token string per line ("\n"-free). OUT, per record: float32[2*ncand] log-probs at the last two prompt
// positions (the last one first), then float32 mean NLL of the scored text, then float32 number of scored tokens.
// MASK: one line per layer of the kept expert ids; the others get a router logit of -inf.
#include "llama.h"
#include "ggml.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
struct State {
    int nl = 0, ne = 0; bool reap = false;
    std::vector<std::vector<char>> keep;                    // layer -> expert -> kept
    std::vector<int> group;                                 // per output token of the running ubatch: group
    std::vector<std::vector<int32_t>> ids;                  // layer -> top-k ids
    std::vector<double> sum, cnt;                           // group x layer x expert
};
static State S;
static int layer_of(const char * n) { const char * p = strrchr(n, '-'); return p ? atoi(p + 1) : -1; }
static bool cb(ggml_tensor * t, bool ask, void *) {
    const char * n = t->name;
    const bool lg = !S.keep.empty() && !strncmp(n, "ffn_moe_logits-", 15);
    const bool tk = S.reap && !strncmp(n, "ffn_moe_topk-", 13);
    const bool we = S.reap && !strncmp(n, "ffn_moe_weighted-", 17);
    if (ask) return lg || tk || we;
    const int l = layer_of(n); if (l < 0 || l >= S.nl) return true;
    if (lg) for (int64_t j = 0; j < t->ne[1]; j++) { float * r = (float *)((char *) t->data + j * t->nb[1]); for (int e = 0; e < S.ne; e++) if (!S.keep[l][e]) r[e] = -INFINITY; }
    if (tk) { auto & v = S.ids[l]; v.resize(t->ne[0] * t->ne[1]); for (int64_t j = 0; j < t->ne[1]; j++) memcpy(&v[j * t->ne[0]], (char *) t->data + j * t->nb[1], t->ne[0] * 4); }
    if (we) {
        if (t->type != GGML_TYPE_F32) { fprintf(stderr, "weighted is %s\n", ggml_type_name(t->type)); exit(1); }
        if ((size_t) t->ne[2] > S.group.size()) { fprintf(stderr, "ubatch split: %ld tokens, expected %zu\n", (long) t->ne[2], S.group.size()); exit(1); }
        for (int64_t j = 0; j < t->ne[2]; j++) for (int64_t k = 0; k < t->ne[1]; k++) {
            const float * r = (const float *)((char *) t->data + j * t->nb[2] + k * t->nb[1]); double s = 0; for (int64_t i = 0; i < t->ne[0]; i++) s += (double) r[i] * r[i];
            size_t x = ((size_t) S.group[j] * S.nl + l) * S.ne + S.ids[l][j * t->ne[1] + k]; S.sum[x] += std::sqrt(s); S.cnt[x] += 1;
        }
    }
    return true;
}
static std::map<std::string, double> TM; static std::chrono::steady_clock::time_point TL;
static bool prof(ggml_tensor * t, bool ask, void *) { auto n = std::chrono::steady_clock::now(); if (ask) { TL = n; return true; } std::string k = t->name; k = k.substr(0, k.find('-')); TM[std::string(ggml_op_name(t->op)) + " " + k] += std::chrono::duration<double>(n - TL).count(); return true; }
struct Rec { int g; std::vector<llama_token> p, s; };
int main(int argc, char ** argv) {
    std::string reap, mask, lora; float scale = 1; int nb = 2048;
    for (int i = 6; i + 1 < argc; i += 2) { std::string a = argv[i]; if (a == "--reap") reap = argv[i+1]; else if (a == "--mask") mask = argv[i+1]; else if (a == "--batch") nb = atoi(argv[i+1]); else if (a == "--lora") lora = argv[i+1]; else if (a == "--scale") scale = atof(argv[i+1]); }
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN && !strstr(t, "unused tensor") && l != GGML_LOG_LEVEL_CONT) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    std::vector<const char *> ps = { argv[1], argv[2] };
    llama_model * m = strcmp(argv[2], "-") ? llama_model_load_from_splits(ps.data(), 2, mp) : llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "no model\n"); return 1; }
    const llama_vocab * v = llama_model_get_vocab(m); const int nv = llama_vocab_n_tokens(v);
    char buf[64]; S.nl = llama_model_n_layer(m); llama_model_meta_val_str(m, "qwen4exp.expert_count", buf, 64); S.ne = atoi(buf);
    if (!mask.empty()) { std::ifstream f(mask); std::string ln; while (std::getline(f, ln)) { std::vector<char> k(S.ne, 0); std::istringstream q(ln); int e; while (q >> e) k[e] = 1; S.keep.push_back(k); } S.keep.resize(S.nl, std::vector<char>(S.ne, 1)); }
    auto tok = [&](const std::string & s) { std::vector<llama_token> o(s.size() + 8); int n = llama_tokenize(v, s.data(), s.size(), o.data(), o.size(), false, true); o.resize(n); return o; };
    std::vector<llama_token> cand; { std::ifstream f(argv[4]); std::string ln; while (std::getline(f, ln)) { auto t = tok(ln); cand.push_back(t[0]); if (t.size() != 1) fprintf(stderr, "candidate '%s' is %zu tokens\n", ln.c_str(), t.size()); } }
    std::ifstream f(argv[3], std::ios::binary); std::stringstream ss; ss << f.rdbuf(); std::string all = ss.str();
    std::vector<Rec> R; std::map<std::string, int> gid; std::vector<std::string> gname; size_t a = 0;
    while (a < all.size()) { size_t b = all.find('\x1e', a); if (b == std::string::npos) b = all.size(); std::string r = all.substr(a, b - a); a = b + 1; size_t x = r.find('\x1f'), y = r.find('\x1f', x + 1);
        std::string g = r.substr(0, x); if (!gid.count(g)) { gid[g] = gname.size(); gname.push_back(g); } R.push_back({ gid[g], tok(r.substr(x + 1, y - x - 1)), y == std::string::npos ? std::vector<llama_token>{} : tok(r.substr(y + 1)) }); }
    S.reap = !reap.empty(); S.ids.resize(S.nl); S.sum.assign(gname.size() * S.nl * S.ne, 0); S.cnt = S.sum;
    auto cp = llama_context_default_params(); cp.n_ctx = nb; cp.n_batch = cp.n_ubatch = nb; cp.n_seq_max = (getenv("NSEQ") ? atoi(getenv("NSEQ")) : 24); cp.kv_unified = true; cp.n_threads = cp.n_threads_batch = 4; cp.no_perf = true;
    if (S.reap || !S.keep.empty()) cp.cb_eval = cb;
    if (getenv("PROF")) cp.cb_eval = prof;
    llama_context * c = llama_init_from_model(m, cp); if (!c) return 1;
    if (!lora.empty()) { llama_adapter_lora * l = llama_adapter_lora_init(m, lora.c_str()); if (!l || llama_set_adapters_lora(c, &l, 1, &scale)) { fprintf(stderr, "add-on not loaded\n"); return 1; } fprintf(stderr, "add-on at %.2f\n", scale); }
    std::vector<size_t> o(R.size()); std::iota(o.begin(), o.end(), 0); std::stable_sort(o.begin(), o.end(), [&](size_t i, size_t j) { if (S.reap && R[i].g != R[j].g) return R[i].g < R[j].g; return R[i].p.size() + R[i].s.size() < R[j].p.size() + R[j].s.size(); });
    const int w = 2 * cand.size() + 2; std::vector<float> out(R.size() * w, NAN); size_t done = 0, seen = 0; auto t0 = std::chrono::steady_clock::now(), last = t0;
    for (size_t q = 0; q < o.size();) {
        llama_batch b = llama_batch_init(nb, 0, 1); S.group.clear(); std::vector<std::pair<size_t, int>> in; // record, first index
        while (q < o.size() && (int) in.size() < (int) cp.n_seq_max) { Rec & r = R[o[q]]; int n = r.p.size() + r.s.size(); if (n > nb) { if (in.empty()) { fprintf(stderr, "record %zu too long (%d)\n", o[q], n); q++; continue; } break; } if (b.n_tokens + n > nb || (S.reap && !in.empty() && R[in[0].first].g != r.g)) break;
            in.push_back({ o[q], b.n_tokens }); for (int i = 0; i < n; i++) { int k = b.n_tokens++; b.token[k] = i < (int) r.p.size() ? r.p[i] : r.s[i - r.p.size()]; b.pos[k] = i; b.n_seq_id[k] = 1; b.seq_id[k][0] = in.size() - 1; b.logits[k] = (S.reap && i % 4 == 0) || i + 2 >= (int) r.p.size() && (i < (int) r.p.size() || i < n); S.group.push_back(r.g); } q++; }
        if (in.empty()) { llama_batch_free(b); continue; }
        llama_memory_clear(llama_get_memory(c), true);
        if (int e = llama_decode(c, b)) { fprintf(stderr, "decode %d\n", e); return 1; }
        for (auto & z : in) { Rec & r = R[z.first]; float * d = &out[z.first * w]; double nll = 0;
            auto lse = [&](const float * l) { float mx = *std::max_element(l, l + nv); double s = 0; for (int i = 0; i < nv; i++) s += std::exp(l[i] - mx); return mx + std::log(s); };
            for (int k = 0; k < 2; k++) { int i = (int) r.p.size() - 1 - k; if (i < 0) continue; const float * l = llama_get_logits_ith(c, z.second + i); double x = lse(l); for (size_t j = 0; j < cand.size(); j++) d[k * cand.size() + j] = l[cand[j]] - x; }
            for (size_t i = 0; i < r.s.size(); i++) { const float * l = llama_get_logits_ith(c, z.second + r.p.size() - 1 + i); nll += lse(l) - l[r.s[i]]; }
            d[w - 2] = r.s.empty() ? NAN : nll / r.s.size(); d[w - 1] = r.s.size(); }
        done += in.size(); seen += b.n_tokens; llama_batch_free(b); auto now = std::chrono::steady_clock::now();
        if (now - last > std::chrono::seconds(20) || q == o.size()) { last = now; double s = std::chrono::duration<double>(now - t0).count(); fprintf(stderr, "%zu/%zu records, %zu tokens, %.1f tok/s\n", done, R.size(), seen, seen / s); }
    }
    FILE * h = fopen(argv[5], "wb"); fwrite(out.data(), 4, out.size(), h); fclose(h);
    if (S.reap) { FILE * h = fopen(reap.c_str(), "w"); for (size_t g = 0; g < gname.size(); g++) for (int l = 0; l < S.nl; l++) { fprintf(h, "%s\t%d", gname[g].c_str(), l); for (int e = 0; e < S.ne; e++) fprintf(h, "\t%.6g:%.0f", S.sum[(g * S.nl + l) * S.ne + e], S.cnt[(g * S.nl + l) * S.ne + e]); fputc('\n', h); } fclose(h); }
    if (getenv("PROF")) { std::vector<std::pair<double, std::string>> v; for (auto & z : TM) v.push_back({ z.second, z.first }); std::sort(v.rbegin(), v.rend()); for (size_t i = 0; i < 25 && i < v.size(); i++) fprintf(stderr, "%.2f %s\n", v[i].first, v[i].second.c_str()); }
    llama_free(c); llama_model_free(m); return 0;
}
