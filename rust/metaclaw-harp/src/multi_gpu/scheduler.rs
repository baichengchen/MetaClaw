//! Independent excitation / mesh-level scheduling. This does not split a solve.
//! One worker owns each device slot; returned results retain input order.
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    thread,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceSlot {
    pub device: usize,
    /// Bytes available to one job, after the caller reserves driver overhead.
    pub memory_bytes: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobCost {
    pub memory_bytes: u64,
    /// Relative positive work estimate; zero is treated as one.
    pub work: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScheduleError {
    NoDevices,
    DuplicateDevice { device: usize },
    JobDoesNotFit { index: usize },
    WorkOverflow,
    Shape,
}
#[derive(Debug)]
pub enum RunError<E> {
    Shape,
    Job { index: usize, error: E },
    WorkerPanicked { index: usize },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    slots: Vec<DeviceSlot>,
    queues: Vec<Vec<usize>>,
    job_count: usize,
}
impl Schedule {
    /// Stable greedy placement: smallest accumulated work among slots which
    /// fit the job, with slot index breaking ties. No timing race affects it.
    /// A slot runs only one job at a time, so memory is never oversubscribed.
    pub fn new(slots: &[DeviceSlot], jobs: &[JobCost]) -> Result<Self, ScheduleError> {
        if slots.is_empty() {
            return Err(ScheduleError::NoDevices);
        }
        for (i, slot) in slots.iter().enumerate() {
            if slots[..i].iter().any(|other| other.device == slot.device) {
                return Err(ScheduleError::DuplicateDevice {
                    device: slot.device,
                });
            }
        }
        let mut queues = vec![Vec::new(); slots.len()];
        let mut load = vec![0u64; slots.len()];
        for (index, job) in jobs.iter().enumerate() {
            let slot = (0..slots.len())
                .filter(|&s| job.memory_bytes <= slots[s].memory_bytes)
                .min_by_key(|&s| (load[s], s))
                .ok_or(ScheduleError::JobDoesNotFit { index })?;
            load[slot] = load[slot]
                .checked_add(job.work.max(1))
                .ok_or(ScheduleError::WorkOverflow)?;
            queues[slot].push(index);
        }
        Ok(Self {
            slots: slots.to_vec(),
            queues,
            job_count: jobs.len(),
        })
    }
    pub fn queues(&self) -> &[Vec<usize>] {
        &self.queues
    }
    pub fn slots(&self) -> &[DeviceSlot] {
        &self.slots
    }
    /// Each callback must create/use/destroy its CUDA resources on this worker
    /// thread and explicitly fence them before it returns. Each error is kept
    /// with its input index; the lowest failed index wins regardless of finish
    /// order. Workers are joined even after an error or a callback panic.
    pub fn run<T: Sync, R: Send, E: Send>(
        &self,
        jobs: &[T],
        run: impl Fn(usize, &T) -> Result<R, E> + Sync,
    ) -> Result<Vec<R>, RunError<E>> {
        if jobs.len() != self.job_count {
            return Err(RunError::Shape);
        }
        // Every indexed output belongs to exactly one queue. Queues were
        // constructed here and are not exposed mutably.
        let gathered = thread::scope(|scope| {
            let mut workers = Vec::new();
            for (slot, queue) in self.queues.iter().enumerate() {
                if queue.is_empty() {
                    continue;
                }
                let device = self.slots[slot].device;
                let run = &run;
                workers.push(scope.spawn(move || {
                    let mut output = Vec::with_capacity(queue.len());
                    for &index in queue {
                        match catch_unwind(AssertUnwindSafe(|| run(device, &jobs[index]))) {
                            Ok(value) => output.push((
                                index,
                                value.map_err(|error| RunError::Job { index, error }),
                            )),
                            Err(_) => {
                                output.push((index, Err(RunError::WorkerPanicked { index })));
                                // After a panic, the slot's driver state is not
                                // trusted. Do not dispatch another job there.
                                break;
                            }
                        }
                    }
                    output
                }));
            }
            let mut gathered = Vec::with_capacity(jobs.len());
            for worker in workers {
                // A callback panic is caught at its input index above. An
                // allocation/system panic here still joins every scoped worker
                // through std's scope cleanup and is not treated as a result.
                gathered.extend(
                    worker
                        .join()
                        .expect("scheduler worker panicked outside callback"),
                );
            }
            gathered
        });
        let mut gathered = gathered;
        gathered.sort_by_key(|(index, _)| *index);
        let mut output = Vec::with_capacity(jobs.len());
        for (_, item) in gathered {
            output.push(item?);
        }
        // A callback panic always inserts an Err before skipping that slot's
        // later work. Thus reaching here requires exactly one result per job.
        if output.len() != jobs.len() {
            return Err(RunError::Shape);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    #[test]
    fn stable_weighted_placement_with_memory_admission() {
        let s = Schedule::new(
            &[
                DeviceSlot {
                    device: 7,
                    memory_bytes: 10,
                },
                DeviceSlot {
                    device: 3,
                    memory_bytes: 20,
                },
            ],
            &[
                JobCost {
                    memory_bytes: 8,
                    work: 5,
                },
                JobCost {
                    memory_bytes: 12,
                    work: 2,
                },
                JobCost {
                    memory_bytes: 8,
                    work: 2,
                },
                JobCost {
                    memory_bytes: 8,
                    work: 1,
                },
            ],
        )
        .unwrap();
        assert_eq!(s.queues(), &[vec![0], vec![1, 2, 3]]);
        assert_eq!(
            Schedule::new(&[], &[]).unwrap_err(),
            ScheduleError::NoDevices
        );
        assert_eq!(
            Schedule::new(
                s.slots(),
                &[JobCost {
                    memory_bytes: 21,
                    work: 1
                }]
            )
            .unwrap_err(),
            ScheduleError::JobDoesNotFit { index: 0 }
        );
    }
    #[test]
    fn result_order_and_single_owner_per_slot() {
        let slots = [
            DeviceSlot {
                device: 0,
                memory_bytes: 10,
            },
            DeviceSlot {
                device: 1,
                memory_bytes: 10,
            },
        ];
        let s = Schedule::new(
            &slots,
            &[JobCost {
                memory_bytes: 1,
                work: 1,
            }; 20],
        )
        .unwrap();
        let active = [AtomicUsize::new(0), AtomicUsize::new(0)];
        let seen = Mutex::new(Vec::new());
        let values: Vec<_> = (0..20).collect();
        let result = s
            .run(&values, |device, value| {
                assert_eq!(active[device].fetch_add(1, Ordering::SeqCst), 0);
                seen.lock().unwrap().push(*value);
                thread::yield_now();
                assert_eq!(active[device].fetch_sub(1, Ordering::SeqCst), 1);
                Ok::<_, ()>(*value * 3)
            })
            .unwrap();
        assert_eq!(result, values.iter().map(|v| v * 3).collect::<Vec<_>>());
        assert_eq!(seen.lock().unwrap().len(), 20);
    }
    #[test]
    fn lowest_input_error_and_callback_panic_join_workers() {
        let s = Schedule::new(
            &[
                DeviceSlot {
                    device: 0,
                    memory_bytes: 1,
                },
                DeviceSlot {
                    device: 1,
                    memory_bytes: 1,
                },
            ],
            &[JobCost {
                memory_bytes: 1,
                work: 1,
            }; 6],
        )
        .unwrap();
        let values: Vec<_> = (0..6).collect();
        assert!(matches!(
            s.run(&values, |_, &v| if v == 1 || v == 4 {
                Err(v)
            } else {
                Ok(v)
            }),
            Err(RunError::Job { index: 1, error: 1 })
        ));
        assert!(matches!(
            s.run(&values, |_, &v| {
                if v == 2 {
                    panic!("injected callback panic")
                }
                Ok::<_, ()>(v)
            }),
            Err(RunError::WorkerPanicked { index: 2 })
        ));
        assert!(matches!(
            s.run(&values[..2], |_, &v| Ok::<_, ()>(v)),
            Err(RunError::Shape)
        ));
    }
}
