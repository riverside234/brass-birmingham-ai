//! 1.4.64: the local worker runs on the machine's performance cores, at High QoS.
//!
//! On a hybrid CPU (physical cores in more than one efficiency class) the worker restricts its own process to the
//! cores of the highest class, one logical processor per core, so its two search lanes never share a core's
//! hyper-threads. It also turns Windows' execution-speed throttling off (High QoS) for itself. Its searches then
//! neither move to efficient cores nor run at their lower clocks, whatever the state of the game window. The ready
//! message reports the placement; the game then keeps its own threads off every logical processor of those cores
//! (`NativeProcess.cs`). On one efficiency class, another platform or more than one processor group, the worker
//! leaves its affinity alone and says why.
//!
//! On a Core Ultra 5 135U (2 performance cores, 10 efficient cores), a search at the default QoS cost 1.3-1.9x as
//! much from one run to the next. Pinned at High QoS it repeats within about 1%; one logical processor per core was
//! about 3% faster in early Canal than both of each core's two.
//!
//! The FFI in `imp` is the workspace's one exception to `unsafe_code = "forbid"` (approved by the user on
//! 2026-12-07). It makes five kernel32 calls, all on the worker's own process, each result checked.

use serde::Serialize;

/// Where the worker runs, as reported in the ready message.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Placement {
    /// Physical cores in all efficiency classes.
    pub cores: u32,
    /// Physical cores in the highest efficiency class.
    pub performance_cores: u32,
    /// Every logical processor of the performance cores (processor group 0); 0 if not hybrid.
    pub performance_mask: u64,
    /// Logical processors of the system (processor group 0).
    pub system_mask: u64,
    /// The worker's process affinity: the first logical processor of each performance core; 0 if not pinned.
    pub affinity_mask: u64,
    /// The process affinity is `affinity_mask`.
    pub pinned: bool,
    /// Execution-speed throttling is off (High QoS).
    pub high_qos: bool,
    /// Why something was not applied.
    pub note: Option<String>,
}

/// One physical core: its efficiency class and its logical processors as (processor group, mask).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Core {
    pub efficiency_class: u8,
    pub groups: Vec<(u16, u64)>,
}

/// Parse a `GetLogicalProcessorInformationEx(RelationProcessorCore)` buffer (64-bit layout): each entry is the
/// relationship (u32) and size (u32), then `PROCESSOR_RELATIONSHIP`: flags (u8), efficiency class (u8), 20 reserved
/// bytes, group count (u16), then that many 16-byte `GROUP_AFFINITY` (mask u64, group u16, 6 reserved bytes).
pub fn parse_cores(raw: &[u8]) -> Option<Vec<Core>> {
    let mut cores = Vec::new();
    let mut at = 0;
    while at < raw.len() {
        let head = raw.get(at..at + 32)?;
        let relationship = u32::from_le_bytes(head[0..4].try_into().ok()?);
        let size = u32::from_le_bytes(head[4..8].try_into().ok()?) as usize;
        let entry = raw.get(at..at.checked_add(size)?)?;
        if size < 32 {
            return None;
        }
        if relationship == 0 {
            let count = u16::from_le_bytes(head[30..32].try_into().ok()?) as usize;
            let mut groups = Vec::with_capacity(count);
            for g in 0..count {
                let affinity = entry.get(32 + 16 * g..32 + 16 * (g + 1))?;
                groups.push((
                    u16::from_le_bytes(affinity[8..10].try_into().ok()?),
                    u64::from_le_bytes(affinity[0..8].try_into().ok()?),
                ));
            }
            cores.push(Core {
                efficiency_class: head[9],
                groups,
            });
        }
        at += size;
    }
    Some(cores)
}

/// On a hybrid CPU whose cores are all in processor group 0: every logical processor of the highest efficiency
/// class, the first logical processor of each of those cores, and how many cores they are; otherwise why not.
pub fn performance_mask(cores: &[Core]) -> std::result::Result<(u64, u64, u32), String> {
    if cores.is_empty() {
        return Err("no processor cores reported".into());
    }
    if cores
        .iter()
        .any(|c| c.groups.is_empty() || c.groups.iter().any(|(g, _)| *g != 0))
    {
        return Err("more than one processor group".into());
    }
    let top = cores.iter().map(|c| c.efficiency_class).max().unwrap_or(0);
    let low = cores.iter().map(|c| c.efficiency_class).min().unwrap_or(0);
    if top == low {
        return Err("one efficiency class".into());
    }
    let fastest: Vec<_> = cores.iter().filter(|c| c.efficiency_class == top).collect();
    let masks = || fastest.iter().flat_map(|c| c.groups.iter().map(|(_, m)| *m));
    let all = masks().fold(0, |a, m| a | m);
    let first = masks().fold(0, |a, m| a | (m & m.wrapping_neg()));
    Ok((all, first, fastest.len() as u32))
}

/// Place this process: High QoS, and the performance cores on a hybrid CPU. Never fails; see `note`.
pub fn place() -> Placement {
    imp::place()
}

#[cfg(all(windows, target_pointer_width = "64"))]
#[allow(unsafe_code)]
mod imp {
    use super::{parse_cores, performance_mask, Core, Placement};
    use std::ffi::c_void;
    use std::io::Error;

    const RELATION_PROCESSOR_CORE: i32 = 0;
    const PROCESS_POWER_THROTTLING: i32 = 4; // PROCESS_INFORMATION_CLASS::ProcessPowerThrottling
    const THROTTLING_VERSION: u32 = 1; // PROCESS_POWER_THROTTLING_CURRENT_VERSION
    const EXECUTION_SPEED: u32 = 1; // PROCESS_POWER_THROTTLING_EXECUTION_SPEED

    /// PROCESS_POWER_THROTTLING_STATE
    #[repr(C)]
    struct Throttling {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetLogicalProcessorInformationEx(
            relationship: i32,
            buffer: *mut u8,
            length: *mut u32,
        ) -> i32;
        fn GetProcessAffinityMask(
            process: *mut c_void,
            process_mask: *mut usize,
            system_mask: *mut usize,
        ) -> i32;
        fn SetProcessAffinityMask(process: *mut c_void, mask: usize) -> i32;
        fn SetProcessInformation(
            process: *mut c_void,
            class: i32,
            information: *const c_void,
            size: u32,
        ) -> i32;
    }

    fn cores() -> Result<Vec<Core>, String> {
        let mut length = 0u32;
        // SAFETY: a null buffer of length 0 only asks for the required length.
        unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                std::ptr::null_mut(),
                &mut length,
            )
        };
        if length == 0 || length > 1 << 20 {
            return Err(format!("processor information size {length}"));
        }
        let mut buffer = vec![0u8; length as usize];
        // SAFETY: the buffer has `length` writable bytes; the call writes at most that many and updates `length`.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                buffer.as_mut_ptr(),
                &mut length,
            )
        };
        if ok == 0 {
            return Err(format!("processor information: {}", Error::last_os_error()));
        }
        buffer.truncate(length as usize);
        parse_cores(&buffer).ok_or_else(|| "malformed processor information".into())
    }

    pub fn place() -> Placement {
        let mut out = Placement::default();
        let mut notes = Vec::new();
        // SAFETY: returns the current process's pseudo-handle, which needs no closing.
        let process = unsafe { GetCurrentProcess() };
        let throttling = Throttling {
            version: THROTTLING_VERSION,
            control_mask: EXECUTION_SPEED,
            state_mask: 0,
        };
        // SAFETY: `throttling` is a live PROCESS_POWER_THROTTLING_STATE, and its exact size is passed.
        out.high_qos = unsafe {
            SetProcessInformation(
                process,
                PROCESS_POWER_THROTTLING,
                (&throttling as *const Throttling).cast(),
                std::mem::size_of::<Throttling>() as u32,
            )
        } != 0;
        if !out.high_qos {
            notes.push(format!("High QoS: {}", Error::last_os_error()));
        }
        match cores() {
            Err(e) => notes.push(e),
            Ok(cores) => {
                out.cores = cores.len() as u32;
                let (mut process_mask, mut system_mask) = (0usize, 0usize);
                // SAFETY: both pointers refer to live locals.
                let ok = unsafe {
                    GetProcessAffinityMask(process, &mut process_mask, &mut system_mask)
                };
                if ok == 0 {
                    notes.push(format!("affinity: {}", Error::last_os_error()));
                } else {
                    out.system_mask = system_mask as u64;
                    match performance_mask(&cores) {
                        Err(e) => notes.push(e),
                        Ok((all, first, count)) => {
                            out.performance_cores = count;
                            out.performance_mask = all & out.system_mask;
                            let affinity = first & out.system_mask;
                            if affinity == 0 {
                                notes.push("performance cores outside the system mask".into());
                            } else {
                                // SAFETY: the current process and a nonzero subset of the system mask.
                                out.pinned =
                                    unsafe { SetProcessAffinityMask(process, affinity as usize) } != 0;
                                if out.pinned {
                                    out.affinity_mask = affinity;
                                } else {
                                    notes.push(format!("affinity: {}", Error::last_os_error()));
                                }
                            }
                        }
                    }
                }
            }
        }
        out.note = (!notes.is_empty()).then(|| notes.join("; "));
        out
    }
}

#[cfg(not(all(windows, target_pointer_width = "64")))]
mod imp {
    use super::Placement;

    pub fn place() -> Placement {
        Placement {
            note: Some("placement needs 64-bit Windows".into()),
            ..Placement::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(relationship: u32, class: u8, groups: &[(u16, u64)]) -> Vec<u8> {
        let size = 32 + 16 * groups.len();
        let mut e = vec![0u8; size];
        e[0..4].copy_from_slice(&relationship.to_le_bytes());
        e[4..8].copy_from_slice(&(size as u32).to_le_bytes());
        e[9] = class;
        e[30..32].copy_from_slice(&(groups.len() as u16).to_le_bytes());
        for (i, (g, m)) in groups.iter().enumerate() {
            e[32 + 16 * i..40 + 16 * i].copy_from_slice(&m.to_le_bytes());
            e[40 + 16 * i..42 + 16 * i].copy_from_slice(&g.to_le_bytes());
        }
        e
    }

    #[test]
    fn hybrid_cores_give_the_highest_class() {
        // The laptop's layout: performance cores at logical processors 0-1 and 10-11, efficient cores elsewhere.
        let mut raw = entry(0, 1, &[(0, 0x3)]);
        for lp in (2..10).chain(12..14) {
            raw.extend(entry(0, 0, &[(0, 1 << lp)]));
        }
        raw.extend(entry(0, 1, &[(0, 0xc00)]));
        let cores = parse_cores(&raw).unwrap();
        assert_eq!(cores.len(), 12);
        assert_eq!(cores[0], Core { efficiency_class: 1, groups: vec![(0, 0x3)] });
        assert_eq!(performance_mask(&cores), Ok((0xc03, 0x401, 2)));
    }

    #[test]
    fn other_layouts_are_left_alone() {
        let one_class: Vec<_> = (0..4).map(|i| Core { efficiency_class: 0, groups: vec![(0, 1 << i)] }).collect();
        assert_eq!(performance_mask(&one_class), Err("one efficiency class".into()));
        let two_groups = vec![
            Core { efficiency_class: 1, groups: vec![(0, 0x3)] },
            Core { efficiency_class: 0, groups: vec![(1, 0x1)] },
        ];
        assert_eq!(performance_mask(&two_groups), Err("more than one processor group".into()));
        assert!(performance_mask(&[]).is_err());
    }

    #[test]
    fn malformed_buffers_and_other_relationships() {
        let mut raw = entry(0, 1, &[(0, 0x3)]);
        raw.extend(entry(2, 0, &[(0, 0xff)])); // a cache entry is skipped
        assert_eq!(parse_cores(&raw).unwrap().len(), 1);
        assert_eq!(parse_cores(&raw[..40]), None); // truncated entry
        let mut short = entry(0, 1, &[(0, 0x3)]);
        short[4..8].copy_from_slice(&8u32.to_le_bytes()); // size below the fixed part
        assert_eq!(parse_cores(&short), None);
        assert_eq!(parse_cores(&[]), Some(vec![]));
    }
}
