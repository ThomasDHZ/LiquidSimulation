#ifndef MemoryPoolHeaderInclude
#define MemoryPoolHeaderInclude

struct MemoryPoolHeader
{
    uint64_t FirstObjectOffset;
    uint     ObjectCount;
    uint     ObjectSize;
};

#endif

