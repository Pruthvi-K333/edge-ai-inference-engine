#include "arena.h"

void arena_init(MemoryArena *arena, uint8_t *backing_buffer, size_t capacity) {
    if (arena == NULL || backing_buffer == NULL) {
        return;
    }
    arena->buffer = backing_buffer;
    arena->capacity = capacity;
    arena->offset = 0;
}

void *arena_alloc(MemoryArena *arena, size_t size) {
    if (arena == NULL || arena->buffer == NULL) {
        return NULL;
    }
    if (arena->offset + size > arena->capacity) {
        return NULL;
    }
    void *ptr = &arena->buffer[arena->offset];
    arena->offset += size;
    return ptr;
}

void arena_reset(MemoryArena *arena) {
    if (arena != NULL) {
        arena->offset = 0;
    }
}
