#ifndef LINGODB_RUNTIME_GPU_CUDA_VECTOR_CUH
#define LINGODB_RUNTIME_GPU_CUDA_VECTOR_CUH

#include "DefinitionHelper.cuh"

#include <cstdint>
namespace cudaRT {

struct Buffer {
   int32_t numElements{0};
   uint8_t* ptr;
   int32_t capacity{0}; // in elements
};

struct BufferIterator {
   virtual bool isValid() = 0;
   virtual void next() = 0;
   virtual Buffer getCurrentBuffer() = 0;
   virtual void iterateEfficient(bool parallel, void (*forEachChunk)(Buffer, void*), void*) = 0;
   static bool isIteratorValid(BufferIterator* iterator);
   static void iteratorNext(BufferIterator* iterator);

   static Buffer iteratorGetCurrentBuffer(BufferIterator* iterator);
   static void destroy(BufferIterator* iterator);
   static void iterate(BufferIterator* iterator, bool parallel, void (*forEachChunk)(Buffer, void*), void* contextPtr) {
      iterator->iterateEfficient(parallel, forEachChunk, contextPtr);
   }
   virtual ~BufferIterator() {}
};

class OneBufferIterator : public BufferIterator {
   Buffer buf;

   public:
   OneBufferIterator(Buffer buffer) : buf(buffer) {}
   bool isValid() override { return true; }
   void next() override {}
   Buffer getCurrentBuffer() override {
      return buf;
   }
   void iterateEfficient(bool parallel, void (*forEachChunk)(Buffer, void*), void* contextPtr) override {
      forEachChunk(buf, contextPtr);
   }
};

struct Vec {
   Buffer* payLoad{nullptr};
   int32_t numElems{0};
   int32_t capacity{64};

   CUDA_HOST_DEVICE Vec() {}
   CUDA_DEVICE ~Vec() {} // should call destroy explicitly instead of relying on destructor!
   CUDA_DEVICE Buffer& operator[](const int32_t index) { return payLoad[index]; }
   CUDA_DEVICE Buffer& back() { return payLoad[numElems - 1]; }
   CUDA_DEVICE int32_t size() const { return numElems; }
   CUDA_DEVICE void destroy();

   // One writer at a time.
   CUDA_DEVICE void push_back(const Buffer& chunk); // NOLINT(readability-identifier-naming)
   CUDA_DEVICE void merge(Vec* other);

   // One writer at a time, while threads of the same block read the list lock-free: the
   // descriptor is written before the count is published.
   CUDA_DEVICE void pushBackPublished(const Buffer& chunk);

   // Lock-free concatenation: reserve() sizes the list once, then each source appends its
   // descriptors. A source that does not fit is dropped and false returned.
   CUDA_DEVICE void reserve(int32_t n);
   CUDA_DEVICE bool appendLockFree(const Vec& src);

   private:
   CUDA_DEVICE void growIfFull();
};
} // namespace cudaRT
#endif //LINGODB_RUNTIME_GPU_CUDA_VECTOR_CUH
