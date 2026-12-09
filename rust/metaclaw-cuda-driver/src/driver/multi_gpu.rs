//! Additive, fenced transport operations for resident slab halos.
use super::*;

impl PinnedUploadBuffer {
    #[doc(hidden)]
    pub fn bytes(&self) -> Result<&[u8], ApiError> {
        if self.poisoned.get() {
            return Err(unknown_transfer());
        }
        // SAFETY: initialized owned pin; every DMA completes before returning.
        Ok(unsafe { std::slice::from_raw_parts(self.pointer, self.bytes) })
    }
}

impl KernelArena {
    /// Read a completed device range into an existing buffer without allocation.
    pub fn read_into(&self, index: usize, offset: usize, out: &mut [u8]) -> Result<(), ApiError> {
        self.synchronize()?;
        let allocation = self
            .allocations
            .get(index)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "read allocation index"))?;
        let end = offset
            .checked_add(out.len())
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "read range overflow"))?;
        if end > allocation.bytes {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "read range outside allocation",
            ));
        }
        if out.is_empty() {
            return Ok(());
        }
        // SAFETY: output is exclusively borrowed, both extents checked, all
        // preceding kernel work fenced; synchronous DtoH completes this copy.
        let status = unsafe {
            (self.context.driver.copy_to_host)(
                out.as_mut_ptr().cast(),
                allocation.ptr + offset as u64,
                out.len(),
            )
        };
        if status != 0 {
            self.fence_failed.set(true);
        }
        check(status, "cuMemcpyDtoH slab range")
    }

    #[doc(hidden)]
    pub fn read_pinned(
        &self,
        index: usize,
        buffer: &mut PinnedUploadBuffer,
        used: usize,
    ) -> Result<(), ApiError> {
        self.read_pinned_at(index, 0, buffer, used)
    }
    #[doc(hidden)]
    pub fn read_pinned_at(
        &self,
        index: usize,
        offset: usize,
        buffer: &mut PinnedUploadBuffer,
        used: usize,
    ) -> Result<(), ApiError> {
        if buffer.poisoned.get()
            || !Rc::ptr_eq(&self.context, &buffer.context)
            || used > buffer.bytes
        {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "pinned read owner or extent",
            ));
        }
        // No slice escaping the pin may coexist with this exclusive borrow.
        let result = self.read_into(
            index,
            offset,
            buffer
                .bytes_mut()?
                .get_mut(..used)
                .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "pinned read extent"))?,
        );
        if result.is_err() {
            buffer.poisoned.set(true);
        }
        result
    }
}
