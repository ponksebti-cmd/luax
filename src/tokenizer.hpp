// luax — byte-level tokeniser.
//
// Every byte is its own token, so the vocabulary is always 256 symbols, there
// is nothing to train, no text can produce an unknown token, and decode()
// reproduces the input byte for byte.
#pragma once

#include <string>
#include <vector>

namespace luax {

struct ByteTokenizer {
    static constexpr int vocab_size = 256;

    static std::vector<int> encode(const std::string& text) {
        std::vector<int> ids(text.size());
        for (size_t i = 0; i < text.size(); ++i) ids[i] = (unsigned char)text[i];
        return ids;
    }

    static std::string decode(const std::vector<int>& ids) {
        std::string s;
        s.reserve(ids.size());
        for (int id : ids) s.push_back((char)(unsigned char)id);
        return s;
    }

    // Human-friendly rendering of a single token, for debugging.
    static std::string printable(int id) {
        if (id == '\n') return "\\n";
        if (id == '\t') return "\\t";
        if (id == ' ') return "\\s";
        if (id >= 32 && id < 127) return std::string(1, (char)id);
        char buf[8];
        snprintf(buf, sizeof(buf), "\\x%02x", (unsigned)id);
        return buf;
    }
};

}  // namespace luax
