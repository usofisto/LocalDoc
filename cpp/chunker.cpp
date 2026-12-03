#include <cstdint>
#include <cstring>

extern "C" {

struct ChunkSpan {
    int start; // byte offset (inclusive, UTF-8 aligned)
    int end;   // byte offset (exclusive, UTF-8 aligned)
};

static inline bool is_utf8_start(unsigned char c) {
    return (c & 0xC0) != 0x80;
}

static inline bool is_split_char(unsigned char c) {
    return c == ' ' || c == '\n' || c == '\t' || c == '\r';
}

// Advance `target_chars` UTF-8 codepoints starting from `byte_pos`, clamped to `text_len`.
static int advance_utf8_chars(const char* text, int text_len, int byte_pos, int target_chars) {
    int chars = 0;
    int pos = byte_pos;
    while (pos < text_len && chars < target_chars) {
        pos++;
        while (pos < text_len && !is_utf8_start(static_cast<unsigned char>(text[pos]))) {
            pos++;
        }
        chars++;
    }
    return pos;
}

// Move backward `target_chars` UTF-8 codepoints from `byte_pos`, clamped to `min_pos`.
static int retreat_utf8_chars(const char* text, int min_pos, int byte_pos, int target_chars) {
    int chars = 0;
    int pos = byte_pos;
    while (pos > min_pos && chars < target_chars) {
        pos--;
        while (pos > min_pos && !is_utf8_start(static_cast<unsigned char>(text[pos]))) {
            pos--;
        }
        chars++;
    }
    return pos;
}

/**
 * Split UTF-8 text into overlapping chunks, snapping to whitespace boundaries
 * when available near the end of each chunk.
 *
 * Returns the number of chunks written to `out_spans` (up to `max_spans`),
 * or -1 on invalid arguments.
 */
int chunk_utf8_text(
    const char* text,
    int text_len,
    int chunk_size,
    int overlap,
    ChunkSpan* out_spans,
    int max_spans
) {
    if (!text || text_len < 0 || chunk_size <= 0 || overlap < 0 || overlap >= chunk_size || !out_spans || max_spans <= 0) {
        return -1;
    }
    if (text_len == 0) {
        return 0;
    }

    int count = 0;
    int start = 0;

    while (start < text_len && count < max_spans) {
        // Skip leading whitespace for cleaner chunks
        while (start < text_len && is_split_char(static_cast<unsigned char>(text[start]))) {
            start++;
        }
        if (start >= text_len) {
            break;
        }

        int raw_end = advance_utf8_chars(text, text_len, start, chunk_size);
        int end = raw_end;

        // If not at end of text, try to snap back to whitespace within the last 25% of the chunk
        if (raw_end < text_len) {
            int search_floor = start + ((raw_end - start) * 3) / 4;
            int snap = raw_end;
            while (snap > search_floor) {
                if (is_split_char(static_cast<unsigned char>(text[snap - 1]))) {
                    end = snap - 1;
                    break;
                }
                snap--;
            }
            // Ensure UTF-8 alignment if no whitespace was found
            while (end > start && end < text_len && !is_utf8_start(static_cast<unsigned char>(text[end]))) {
                end--;
            }
            if (end <= start) {
                end = raw_end;
            }
        }

        // Trim trailing whitespace
        while (end > start && is_split_char(static_cast<unsigned char>(text[end - 1]))) {
            end--;
        }

        if (end > start) {
            out_spans[count].start = start;
            out_spans[count].end = end;
            count++;
        }

        if (raw_end >= text_len) {
            break;
        }

        int next_start = retreat_utf8_chars(text, start + 1, end, overlap);
        if (next_start <= start) {
            next_start = end;
        }
        start = next_start;
    }

    return count;
}

} // extern "C"
