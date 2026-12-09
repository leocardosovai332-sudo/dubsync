//! Exact RFC 3533 / RFC 7845 Ogg Opus packet-level parser, validator, and stitcher.
//!
//! Combines `K` independently encoded `libopus` (`-frame_duration 20 -f opus`) chunks
//! into a single sample-accurate Ogg Opus bitstream (`dub_stitched_<track>.opus`) with
//! O(1) streaming RAM, native Ogg CRC-32 validation, Opus TOC duration checking
//! (RFC 6716), monotonic page sequence numbers, and exact `granule_position = pre_skip + N_total`
//! on the EOS page.

use crate::error::{DubsyncError, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// Standard 20 ms Opus frame duration at 48 kHz (`960` samples).
pub const OPUS_FRAME_SAMPLES_48K: u64 = 960;

/// Maximum lacing segments allowed per Ogg page (RFC 3533 §6).
const MAX_SEGMENTS_PER_PAGE: usize = 255;

/// Target audio packets per Ogg page (~1.0 s at 20 ms/packet).
const TARGET_PACKETS_PER_AUDIO_PAGE: usize = 50;

/// Ogg page header magic bytes (`"OggS"`).
const OGG_CAPTURE_PATTERN: [u8; 4] = *b"OggS";

/// Ogg header_type flags (RFC 3533 §6).
const OGG_FLAG_CONTINUED: u8 = 0x01;
const OGG_FLAG_BOS: u8 = 0x02;
const OGG_FLAG_EOS: u8 = 0x04;

/// Ogg CRC-32 lookup table: direct MSB-first polynomial `0x04C11DB7`, init `0`,
/// no bit reflection, final XOR `0` (RFC 3533 §6).
const OGG_CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut r = (i as u32) << 24;
        let mut j = 0;
        while j < 8 {
            if (r & 0x8000_0000) != 0 {
                r = (r << 1) ^ 0x04C1_1DB7;
            } else {
                r <<= 1;
            }
            j += 1;
        }
        table[i] = r;
        i += 1;
    }
    table
};

/// Compute the native Ogg CRC-32 over `data` (polynomial `0x04C11DB7`, MSB-first,
/// init `0`, unreflected, final XOR `0`).
pub fn ogg_crc32(data: &[u8]) -> u32 {
    ogg_crc32_update(0, data)
}

/// Update a running Ogg CRC-32 state with `data`.
#[inline]
pub fn ogg_crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc = (crc << 8) ^ OGG_CRC_TABLE[(((crc >> 24) as u8) ^ b) as usize];
    }
    crc
}

/// Compute the Ogg CRC-32 of a page given its 27-byte header (bytes `22..26` are
/// treated as zero regardless of their current content), `segment_table`, and `body`.
pub fn compute_ogg_page_crc(header: &[u8; 27], segment_table: &[u8], body: &[u8]) -> u32 {
    let mut crc = ogg_crc32_update(0, &header[..22]);
    crc = ogg_crc32_update(crc, &[0u8; 4]);
    crc = ogg_crc32_update(crc, &header[26..27]);
    crc = ogg_crc32_update(crc, segment_table);
    ogg_crc32_update(crc, body)
}

/// Parse an Opus packet's TOC byte (RFC 6716 §3.1 & §3.2) and return its exact
/// decoded duration in 48 kHz samples (`120..=5760` per RFC 6716).
pub fn opus_packet_samples_48k(packet: &[u8]) -> Result<u64> {
    if packet.is_empty() {
        return Err(DubsyncError::FfmpegFailed {
            stderr: "empty Opus audio packet (missing TOC byte)".into(),
        });
    }
    let toc = packet[0];
    let config = (toc >> 3) & 0x1F;
    let frame_samples: u64 = match config {
        // SILK-only (NB / MB / WB)
        0 | 4 | 8 => 480,    // 10 ms
        1 | 5 | 9 => 960,    // 20 ms
        2 | 6 | 10 => 1920,  // 40 ms
        3 | 7 | 11 => 2880,  // 60 ms
        // Hybrid (SWB / FB)
        12 | 14 => 480,      // 10 ms
        13 | 15 => 960,      // 20 ms
        // CELT-only (NB / WB / SWB / FB)
        16 | 20 | 24 | 28 => 120, // 2.5 ms
        17 | 21 | 25 | 29 => 240, // 5 ms
        18 | 22 | 26 | 30 => 480, // 10 ms
        19 | 23 | 27 | 31 => 960, // 20 ms
        _ => unreachable!(),
    };

    let code = toc & 0x03;
    let frame_count: u64 = match code {
        0 => 1,
        1 | 2 => 2,
        3 => {
            if packet.len() < 2 {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: "truncated Opus code-3 packet (missing frame-count byte)".into(),
                });
            }
            let m = (packet[1] & 0x3F) as u64;
            if m == 0 || m > 48 {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: format!("invalid Opus code-3 frame count M={m}"),
                });
            }
            m
        }
        _ => unreachable!(),
    };

    let total = frame_samples.saturating_mul(frame_count);
    // RFC 6716 §3.2.5: maximum packet duration is 120 ms (5760 samples at 48 kHz).
    if total == 0 || total > 5760 {
        return Err(DubsyncError::FfmpegFailed {
            stderr: format!("Opus packet duration out of RFC 6716 bounds: {total} samples"),
        });
    }
    Ok(total)
}

/// Extract `pre_skip` from an `OpusHead` packet (RFC 7845 §5.1).
pub fn parse_opus_head_pre_skip(head: &[u8]) -> Result<u64> {
    if head.len() < 19 || &head[..8] != b"OpusHead" {
        return Err(DubsyncError::FfmpegFailed {
            stderr: format!(
                "invalid OpusHead packet (len={}, magic={:?})",
                head.len(),
                head.get(..8)
            ),
        });
    }
    Ok(u16::from_le_bytes([head[10], head[11]]) as u64)
}

/// Streaming Ogg logical-bitstream packet reader with CRC-32 validation and
/// RFC 3533 multi-page packet reassembly (including zero-byte lacing terminators
/// for packets whose byte length is an exact multiple of 255).
pub struct OggPacketReader<R: Read> {
    reader: R,
    expected_serial: Option<u32>,
    expected_seq: u32,
    seen_bos: bool,
    seen_eos: bool,
    /// Reassembly buffer for a packet spanning across lacing segments / pages.
    cur_packet: Vec<u8>,
    in_progress: bool,
    /// Complete packets extracted from the most recently read Ogg page,
    /// queued in FIFO order.
    ready: std::collections::VecDeque<Vec<u8>>,
    /// Reusable page body buffer (<= 65,025 bytes).
    page_body: Vec<u8>,
}

impl<R: Read> OggPacketReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            expected_serial: None,
            expected_seq: 0,
            seen_bos: false,
            seen_eos: false,
            cur_packet: Vec::new(),
            in_progress: false,
            ready: std::collections::VecDeque::new(),
            page_body: Vec::new(),
        }
    }

    pub fn bitstream_serial(&self) -> Option<u32> {
        self.expected_serial
    }

    /// Read the next complete Ogg packet, or `Ok(None)` at clean EOF.
    pub fn next_packet(&mut self) -> Result<Option<Vec<u8>>> {
        loop {
            if let Some(pkt) = self.ready.pop_front() {
                return Ok(Some(pkt));
            }
            if !self.read_next_page()? {
                if self.in_progress {
                    return Err(DubsyncError::FfmpegFailed {
                        stderr: "truncated Ogg stream: unterminated packet at EOF".into(),
                    });
                }
                return Ok(None);
            }
        }
    }

    fn read_exact_or_eof(&mut self, buf: &mut [u8]) -> Result<bool> {
        let mut filled = 0usize;
        while filled < buf.len() {
            match self.reader.read(&mut buf[filled..]) {
                Ok(0) => {
                    if filled == 0 {
                        return Ok(false);
                    }
                    return Err(DubsyncError::FfmpegFailed {
                        stderr: format!(
                            "unexpected EOF inside Ogg page header ({filled}/{} bytes)",
                            buf.len()
                        ),
                    });
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(true)
    }

    fn read_next_page(&mut self) -> Result<bool> {
        let mut hdr = [0u8; 27];
        if !self.read_exact_or_eof(&mut hdr)? {
            return Ok(false);
        }
        if hdr[0..4] != OGG_CAPTURE_PATTERN {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!("invalid Ogg capture pattern: {:02x?}", &hdr[0..4]),
            });
        }
        if hdr[4] != 0 {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!("unsupported Ogg stream structure version: {}", hdr[4]),
            });
        }
        let header_type = hdr[5];
        let serial = u32::from_le_bytes([hdr[14], hdr[15], hdr[16], hdr[17]]);
        let page_seq = u32::from_le_bytes([hdr[18], hdr[19], hdr[20], hdr[21]]);
        let stored_crc = u32::from_le_bytes([hdr[22], hdr[23], hdr[24], hdr[25]]);
        let num_segments = hdr[26] as usize;

        let mut seg_table = [0u8; 255];
        let segs = &mut seg_table[..num_segments];
        self.reader.read_exact(segs)?;

        let body_len: usize = segs.iter().map(|&s| s as usize).sum();
        self.page_body.resize(body_len, 0);
        self.reader.read_exact(&mut self.page_body)?;

        let computed_crc = compute_ogg_page_crc(&hdr, segs, &self.page_body);
        if computed_crc != stored_crc {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!(
                    "Ogg page CRC-32 mismatch on page #{page_seq}: stored=0x{stored_crc:08x}, computed=0x{computed_crc:08x}"
                ),
            });
        }

        if let Some(exp_serial) = self.expected_serial {
            if serial != exp_serial {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: format!(
                        "unexpected Ogg bitstream serial 0x{serial:08x} (expected 0x{exp_serial:08x})"
                    ),
                });
            }
        } else {
            self.expected_serial = Some(serial);
        }

        if !self.seen_bos {
            if (header_type & OGG_FLAG_BOS) == 0 {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: "first Ogg page missing BOS flag (0x02)".into(),
                });
            }
            self.seen_bos = true;
        }
        if page_seq != self.expected_seq {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!(
                    "non-monotonic Ogg page_sequence_number: got {page_seq}, expected {}",
                    self.expected_seq
                ),
            });
        }
        self.expected_seq = self.expected_seq.wrapping_add(1);
        if (header_type & OGG_FLAG_EOS) != 0 {
            self.seen_eos = true;
        }

        let continued = (header_type & OGG_FLAG_CONTINUED) != 0;
        if continued && !self.in_progress {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!(
                    "Ogg page #{page_seq} marked continued (0x01) with no packet in progress"
                ),
            });
        }
        if !continued && self.in_progress {
            return Err(DubsyncError::FfmpegFailed {
                stderr: format!(
                    "Ogg page #{page_seq} started fresh packet while previous packet was unterminated"
                ),
            });
        }

        let mut offset = 0usize;
        for &lacing in segs.iter() {
            let len = lacing as usize;
            self.cur_packet
                .extend_from_slice(&self.page_body[offset..offset + len]);
            offset += len;
            if lacing < 255 {
                // Packet completes (including `lacing == 0` terminating an exact multiple of 255).
                let pkt = std::mem::take(&mut self.cur_packet);
                self.in_progress = false;
                self.ready.push_back(pkt);
            } else {
                self.in_progress = true;
            }
        }
        Ok(true)
    }
}

/// Streaming RFC 3533 / RFC 7845 Ogg Opus page writer.
pub struct OggOpusWriter<W: Write> {
    writer: BufWriter<W>,
    serial: u32,
    page_seq: u32,
    pending_segments: Vec<u8>,
    pending_body: Vec<u8>,
    pending_packets: usize,
    pending_samples: u64,
    cum_flushed_samples: u64,
    /// One-packet lookahead so the very last packet can always be stamped with
    /// `EOS` (`0x04`) and the exact `granule_position = pre_skip + N_total`.
    deferred_last: Option<(Vec<u8>, u64)>,
}

impl<W: Write> OggOpusWriter<W> {
    pub fn new(writer: W, serial: u32) -> Self {
        Self {
            writer: BufWriter::with_capacity(256 * 1024, writer),
            serial,
            page_seq: 0,
            pending_segments: Vec::with_capacity(MAX_SEGMENTS_PER_PAGE),
            pending_body: Vec::with_capacity(64 * 1024),
            pending_packets: 0,
            pending_samples: 0,
            cum_flushed_samples: 0,
            deferred_last: None,
        }
    }

    fn write_raw_page(
        &mut self,
        header_type: u8,
        granule_position: u64,
        segments: &[u8],
        body: &[u8],
    ) -> Result<()> {
        debug_assert!(segments.len() <= MAX_SEGMENTS_PER_PAGE);
        let mut hdr = [0u8; 27];
        hdr[0..4].copy_from_slice(&OGG_CAPTURE_PATTERN);
        hdr[4] = 0; // version
        hdr[5] = header_type;
        hdr[6..14].copy_from_slice(&granule_position.to_le_bytes());
        hdr[14..18].copy_from_slice(&self.serial.to_le_bytes());
        hdr[18..22].copy_from_slice(&self.page_seq.to_le_bytes());
        // bytes 22..26 stay 0 for CRC calculation
        hdr[26] = segments.len() as u8;
        let crc = compute_ogg_page_crc(&hdr, segments, body);
        hdr[22..26].copy_from_slice(&crc.to_le_bytes());

        self.writer.write_all(&hdr)?;
        self.writer.write_all(segments)?;
        self.writer.write_all(body)?;
        self.page_seq = self.page_seq.wrapping_add(1);
        Ok(())
    }

    /// Encode a single packet into one or more dedicated Ogg pages (used for
    /// `OpusHead` on page 0 and `OpusTags` on page 1+, and as fallback if a
    /// single audio packet ever exceeds 255 lacing segments).
    fn write_standalone_packet(
        &mut self,
        packet: &[u8],
        bos: bool,
        eos: bool,
        granule: u64,
    ) -> Result<()> {
        let mut segments = Vec::with_capacity(packet.len() / 255 + 1);
        let mut rem = packet.len();
        while rem >= 255 {
            segments.push(255);
            rem -= 255;
        }
        segments.push(rem as u8);

        let mut seg_idx = 0usize;
        let mut body_idx = 0usize;
        let mut first_page = true;
        while seg_idx < segments.len() {
            let take = (segments.len() - seg_idx).min(MAX_SEGMENTS_PER_PAGE);
            let page_segs = &segments[seg_idx..seg_idx + take];
            let page_body_len: usize = page_segs.iter().map(|&s| s as usize).sum();
            let is_last_page = seg_idx + take == segments.len();

            let mut flags = 0u8;
            if !first_page {
                flags |= OGG_FLAG_CONTINUED;
            }
            if bos && first_page {
                flags |= OGG_FLAG_BOS;
            }
            if eos && is_last_page {
                flags |= OGG_FLAG_EOS;
            }
            let page_granule = if is_last_page { granule } else { u64::MAX };
            self.write_raw_page(
                flags,
                page_granule,
                page_segs,
                &packet[body_idx..body_idx + page_body_len],
            )?;

            seg_idx += take;
            body_idx += page_body_len;
            first_page = false;
        }
        Ok(())
    }

    /// Write `OpusHead` (page 0, BOS, `granule = 0`) and `OpusTags` (page 1+, `granule = 0`).
    pub fn write_headers(&mut self, opus_head: &[u8], opus_tags: &[u8]) -> Result<()> {
        self.write_standalone_packet(opus_head, true, false, 0)?;
        self.write_standalone_packet(opus_tags, false, false, 0)?;
        Ok(())
    }

    fn flush_pending_audio_page(&mut self, is_eos: bool, override_granule: Option<u64>) -> Result<()> {
        if self.pending_segments.is_empty() {
            return Ok(());
        }
        let target_granule = override_granule
            .unwrap_or_else(|| self.cum_flushed_samples + self.pending_samples);
        let flags = if is_eos { OGG_FLAG_EOS } else { 0 };
        let segs = std::mem::take(&mut self.pending_segments);
        let body = std::mem::take(&mut self.pending_body);
        self.write_raw_page(flags, target_granule, &segs, &body)?;
        self.pending_segments = segs;
        self.pending_segments.clear();
        self.pending_body = body;
        self.pending_body.clear();
        self.cum_flushed_samples = target_granule;
        self.pending_packets = 0;
        self.pending_samples = 0;
        Ok(())
    }

    fn enqueue_non_final_packet(&mut self, packet: &[u8], pkt_samples: u64) -> Result<()> {
        let needed_segs = packet.len() / 255 + 1;
        if needed_segs > MAX_SEGMENTS_PER_PAGE {
            self.flush_pending_audio_page(false, None)?;
            let target_granule = self.cum_flushed_samples + pkt_samples;
            self.write_standalone_packet(packet, false, false, target_granule)?;
            self.cum_flushed_samples = target_granule;
            return Ok(());
        }
        if !self.pending_segments.is_empty()
            && (self.pending_segments.len() + needed_segs > MAX_SEGMENTS_PER_PAGE
                || self.pending_packets >= TARGET_PACKETS_PER_AUDIO_PAGE)
        {
            self.flush_pending_audio_page(false, None)?;
        }

        let mut rem = packet.len();
        while rem >= 255 {
            self.pending_segments.push(255);
            rem -= 255;
        }
        self.pending_segments.push(rem as u8);
        self.pending_body.extend_from_slice(packet);
        self.pending_packets += 1;
        self.pending_samples += pkt_samples;
        Ok(())
    }

    /// Push one kept Opus audio packet with its validated 48 kHz duration `pkt_samples`.
    pub fn push_audio_packet(&mut self, packet: Vec<u8>, pkt_samples: u64) -> Result<()> {
        if let Some((prev_pkt, prev_samples)) = self.deferred_last.replace((packet, pkt_samples)) {
            self.enqueue_non_final_packet(&prev_pkt, prev_samples)?;
        }
        Ok(())
    }

    /// Finalize the stream: emit the final packet on the EOS page with
    /// `granule_position = final_granule` (`pre_skip + N_total`) and flush the writer.
    pub fn finish(mut self, final_granule: u64) -> Result<()> {
        let Some((last_pkt, last_samples)) = self.deferred_last.take() else {
            return Err(DubsyncError::FfmpegFailed {
                stderr: "cannot finalize Ogg Opus stream with 0 audio packets".into(),
            });
        };

        let needed_segs = last_pkt.len() / 255 + 1;
        if needed_segs > MAX_SEGMENTS_PER_PAGE {
            self.flush_pending_audio_page(false, None)?;
            if final_granule <= self.cum_flushed_samples {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: format!(
                        "invalid final Ogg Opus granule {final_granule} <= previous page granule {}",
                        self.cum_flushed_samples
                    ),
                });
            }
            self.write_standalone_packet(&last_pkt, false, true, final_granule)?;
        } else {
            if !self.pending_segments.is_empty()
                && self.pending_segments.len() + needed_segs > MAX_SEGMENTS_PER_PAGE
            {
                self.flush_pending_audio_page(false, None)?;
            }
            if final_granule <= self.cum_flushed_samples {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: format!(
                        "invalid final Ogg Opus granule {final_granule} <= previous page granule {}",
                        self.cum_flushed_samples
                    ),
                });
            }
            let mut rem = last_pkt.len();
            while rem >= 255 {
                self.pending_segments.push(255);
                rem -= 255;
            }
            self.pending_segments.push(rem as u8);
            self.pending_body.extend_from_slice(&last_pkt);
            self.pending_packets += 1;
            self.pending_samples += last_samples;
            self.flush_pending_audio_page(true, Some(final_granule))?;
        }

        self.writer.flush()?;
        Ok(())
    }
}

/// Summary statistics returned by [`stitch_opus_chunks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StitchOpusStats {
    pub pre_skip: u64,
    pub kept_packets: u64,
    pub cum_audio_samples: u64,
    pub final_granule: u64,
}

/// Stitch `K` Ogg Opus chunk files (`opus_chunk_<track>_<k>.opus`) into a single
/// RFC 7845 Ogg Opus file (`out_path`) with sample-exact packet boundaries:
///
/// - Block `0`: keep packets `0 .. p_1`, discard tail flush.
/// - Block `k` (`1 <= k < K - 1`): discard `preroll_packets` (`W`), keep `p_{k+1} - p_k`,
///   discard tail flush.
/// - Block `K - 1`: discard `preroll_packets` (`W`), keep ALL remaining packets to EOF.
///
/// Validates Ogg CRC-32 on every page, identical `OpusHead` across all `K` chunks,
/// RFC 6716 TOC packet duration (`960` samples on non-final packets,
/// `cum_audio_samples >= pre_skip + n_total`), writes exact `granule_position = pre_skip + n_total`
/// on the EOS page, and immediately removes each chunk file after it is consumed
/// (as well as any remaining chunks and partial `out_path` on error).
pub fn stitch_opus_chunks(
    chunk_paths: &[PathBuf],
    split_packets: &[u64],
    preroll_packets: u64,
    n_total_frames: u64,
    out_path: &Path,
) -> Result<StitchOpusStats> {
    let k_count = chunk_paths.len();
    if k_count < 2 || split_packets.len() != k_count - 1 {
        return Err(DubsyncError::FfmpegFailed {
            stderr: format!(
                "invalid Opus stitch plan: {} chunks for {} split points",
                k_count,
                split_packets.len()
            ),
        });
    }

    // RAII cleanup guard: removes partial output and any remaining chunk files on error.
    struct CleanupOnErr<'a> {
        chunks: &'a [PathBuf],
        out: &'a Path,
        disarm_out: bool,
    }
    impl Drop for CleanupOnErr<'_> {
        fn drop(&mut self) {
            for p in self.chunks {
                let _ = std::fs::remove_file(p);
            }
            if !self.disarm_out {
                let _ = std::fs::remove_file(self.out);
            }
        }
    }
    let mut cleanup = CleanupOnErr {
        chunks: chunk_paths,
        out: out_path,
        disarm_out: false,
    };

    let out_file = File::create(out_path)?;
    let mut writer_opt: Option<OggOpusWriter<File>> = None;
    let mut ref_opus_head: Option<Vec<u8>> = None;
    let mut pre_skip: u64 = 0;
    let mut kept_packets: u64 = 0;
    let mut cum_audio_samples: u64 = 0;

    for (chunk_idx, chunk_path) in chunk_paths.iter().enumerate() {
        let is_first = chunk_idx == 0;
        let is_last = chunk_idx + 1 == k_count;
        let skip_count = if is_first { 0 } else { preroll_packets };
        let keep_exact: Option<u64> = if is_first {
            Some(split_packets[0])
        } else if !is_last {
            Some(split_packets[chunk_idx].saturating_sub(split_packets[chunk_idx - 1]))
        } else {
            None
        };

        {
            let file = File::open(chunk_path)?;
            let mut reader = OggPacketReader::new(BufReader::with_capacity(256 * 1024, file));

            let head = reader.next_packet()?.ok_or_else(|| DubsyncError::FfmpegFailed {
                stderr: format!(
                    "Opus chunk {} missing OpusHead packet: {}",
                    chunk_idx,
                    chunk_path.display()
                ),
            })?;
            let chunk_pre_skip = parse_opus_head_pre_skip(&head)?;

            let tags = reader.next_packet()?.ok_or_else(|| DubsyncError::FfmpegFailed {
                stderr: format!(
                    "Opus chunk {} missing OpusTags packet: {}",
                    chunk_idx,
                    chunk_path.display()
                ),
            })?;
            if tags.len() < 8 || &tags[..8] != b"OpusTags" {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: format!("Opus chunk {} packet 1 is not OpusTags", chunk_idx),
                });
            }

            if is_first {
                pre_skip = chunk_pre_skip;
                let serial = reader.bitstream_serial().unwrap_or(0x4455_4253);
                let mut w = OggOpusWriter::new(out_file.try_clone()?, serial);
                w.write_headers(&head, &tags)?;
                writer_opt = Some(w);
                ref_opus_head = Some(head);
            } else if ref_opus_head.as_deref() != Some(head.as_slice()) {
                return Err(DubsyncError::FfmpegFailed {
                    stderr: format!(
                        "OpusHead mismatch in chunk {} (cannot stitch heterogeneous Opus streams)",
                        chunk_idx
                    ),
                });
            }

            let writer = writer_opt.as_mut().expect("writer initialized on chunk 0");

            // Skip preroll packets (for k >= 1).
            for s in 0..skip_count {
                if reader.next_packet()?.is_none() {
                    return Err(DubsyncError::FfmpegFailed {
                        stderr: format!(
                            "Opus chunk {} ended prematurely during preroll ({s}/{skip_count})",
                            chunk_idx
                        ),
                    });
                }
            }

            if let Some(target_keep) = keep_exact {
                for idx_in_chunk in 0..target_keep {
                    let pkt = reader.next_packet()?.ok_or_else(|| DubsyncError::FfmpegFailed {
                        stderr: format!(
                            "Opus chunk {} ended prematurely ({idx_in_chunk}/{target_keep} kept packets)",
                            chunk_idx
                        ),
                    })?;
                    let pkt_samples = opus_packet_samples_48k(&pkt)?;
                    if pkt_samples != OPUS_FRAME_SAMPLES_48K {
                        return Err(DubsyncError::FfmpegFailed {
                            stderr: format!(
                                "Opus chunk {} packet {} has duration {} samples (expected {})",
                                chunk_idx, idx_in_chunk, pkt_samples, OPUS_FRAME_SAMPLES_48K
                            ),
                        });
                    }
                    cum_audio_samples += pkt_samples;
                    kept_packets += 1;
                    writer.push_audio_packet(pkt, pkt_samples)?;
                }
                // Drain/validate remaining tail-flush pages' CRC before discarding?
                // Reading remaining packets verifies integrity of the entire chunk file.
                while reader.next_packet()?.is_some() {}
            } else {
                // Final block `K - 1`: keep ALL packets until EOF.
                let mut prev_tail_pkt: Option<(Vec<u8>, u64)> = None;
                let mut tail_kept = 0u64;
                while let Some(pkt) = reader.next_packet()? {
                    let pkt_samples = opus_packet_samples_48k(&pkt)?;
                    if let Some((prev, prev_samples)) = prev_tail_pkt.replace((pkt, pkt_samples)) {
                        if prev_samples != OPUS_FRAME_SAMPLES_48K {
                            return Err(DubsyncError::FfmpegFailed {
                                stderr: format!(
                                    "Opus final chunk non-final packet has duration {} samples (expected {})",
                                    prev_samples, OPUS_FRAME_SAMPLES_48K
                                ),
                            });
                        }
                        cum_audio_samples += prev_samples;
                        kept_packets += 1;
                        tail_kept += 1;
                        writer.push_audio_packet(prev, prev_samples)?;
                    }
                }
                if let Some((last_pkt, last_samples)) = prev_tail_pkt {
                    cum_audio_samples += last_samples;
                    kept_packets += 1;
                    tail_kept += 1;
                    writer.push_audio_packet(last_pkt, last_samples)?;
                }
                if tail_kept == 0 {
                    return Err(DubsyncError::FfmpegFailed {
                        stderr: "Opus final chunk produced 0 audio packets after preroll".into(),
                    });
                }
            }
        }

        // Delete this chunk immediately after consuming it to minimize temp disk usage.
        let _ = std::fs::remove_file(chunk_path);
    }

    let final_granule = pre_skip.saturating_add(n_total_frames);
    if cum_audio_samples < final_granule {
        return Err(DubsyncError::FfmpegFailed {
            stderr: format!(
                "stitched Opus audio samples ({cum_audio_samples}) < required pre_skip + N_total ({final_granule})"
            ),
        });
    }

    let writer = writer_opt.take().expect("writer initialized");
    writer.finish(final_granule)?;
    drop(out_file);
    cleanup.disarm_out = true;

    Ok(StitchOpusStats {
        pre_skip,
        kept_packets,
        cum_audio_samples,
        final_granule,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn ogg_crc32_matches_rfc3533_and_known_ffmpeg_page() {
        // Real OpusHead BOS page header generated by FFmpeg (5.1 surround, 27-byte payload).
        // Stored CRC bytes 22..26 = [0x64, 0xC5, 0x5A, 0x9B] -> 0x9B5AC564 LE.
        let page: [u8; 55] = [
            0x4f, 0x67, 0x67, 0x53, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x1c, 0x9e, 0xa4, 0xcc, 0x00, 0x00, 0x00, 0x00, 0x64, 0xc5, 0x5a, 0x9b, 0x01, 0x1b,
            0x4f, 0x70, 0x75, 0x73, 0x48, 0x65, 0x61, 0x64, 0x01, 0x06, 0x38, 0x01, 0x80, 0xbb,
            0x00, 0x00, 0x00, 0x00, 0x01, 0x04, 0x02, 0x00, 0x04, 0x01, 0x02, 0x03, 0x05,
        ];
        let hdr: [u8; 27] = page[..27].try_into().unwrap();
        let stored_crc = u32::from_le_bytes([hdr[22], hdr[23], hdr[24], hdr[25]]);
        let computed = compute_ogg_page_crc(&hdr, &page[27..28], &page[28..]);
        assert_eq!(computed, stored_crc, "CRC-32 must match FFmpeg Ogg page exactly");

        // Corrupt 1 bit in payload -> reader must reject CRC mismatch.
        let mut corrupted = page;
        corrupted[30] ^= 0x01;
        let mut r = OggPacketReader::new(Cursor::new(&corrupted[..]));
        let err = r.next_packet().unwrap_err();
        assert!(
            format!("{err}").contains("CRC-32 mismatch"),
            "expected CRC mismatch error, got: {err}"
        );
    }

    #[test]
    fn ogg_packet_reassembly_handles_multipage_and_exact_255_multiples() {
        // Test packets of exact 0, 255, 510 bytes and a huge 70,000-byte packet spanning >1 page!
        let head = b"OpusHead\x01\x02\x38\x01\x80\xbb\x00\x00\x00\x00\x00".to_vec();
        let mut tags = b"OpusTags".to_vec();
        tags.extend_from_slice(&vec![b'X'; 510 - 8]); // exact 510 bytes (255 * 2 + 0 terminator)

        let mut p_255 = vec![0xFCu8; 255]; // TOC 0xFC = CELT 20ms, 1 frame; exact 255 bytes
        p_255[1] = 0xAA;
        let mut p_510 = vec![0xFCu8; 510]; // exact 510 bytes
        p_510[509] = 0x55;
        let mut p_huge = vec![0xFCu8; 70_000]; // spans 2 Ogg pages (> 255 * 255 = 65025)
        for (i, b) in p_huge.iter_mut().enumerate().skip(1) {
            *b = (i % 251) as u8;
        }
        let p_last = vec![0xFCu8, 0x11, 0x22, 0x33];

        let mut raw = Vec::new();
        {
            let mut w = OggOpusWriter::new(&mut raw, 0x1234_5678);
            w.write_headers(&head, &tags).expect("write headers");
            w.push_audio_packet(p_255.clone(), 960).unwrap();
            w.push_audio_packet(p_510.clone(), 960).unwrap();
            w.push_audio_packet(p_huge.clone(), 960).unwrap();
            w.push_audio_packet(p_last.clone(), 960).unwrap();
            w.finish(312 + 3500).expect("finish");
        }

        let mut r = OggPacketReader::new(Cursor::new(&raw));
        let mut decoded = Vec::new();
        while let Some(pkt) = r.next_packet().expect("read pkt") {
            decoded.push(pkt);
        }
        assert_eq!(decoded.len(), 6);
        assert_eq!(decoded[0], head);
        assert_eq!(decoded[1], tags);
        assert_eq!(decoded[2], p_255);
        assert_eq!(decoded[3], p_510);
        assert_eq!(decoded[4], p_huge);
        assert_eq!(decoded[5], p_last);
        assert_eq!(r.bitstream_serial(), Some(0x1234_5678));
    }

    #[test]
    fn opus_toc_duration_parsing_covers_silk_hybrid_celt_and_code3() {
        // config=1 (SILK 20ms), code=0 (1 frame) -> 960
        assert_eq!(opus_packet_samples_48k(&[1 << 3]).unwrap(), 960);
        // config=19 (CELT 20ms), code=0 -> 960
        assert_eq!(opus_packet_samples_48k(&[19 << 3]).unwrap(), 960);
        // config=16 (CELT 2.5ms), code=1 (2 frames) -> 240
        assert_eq!(opus_packet_samples_48k(&[(16 << 3) | 1]).unwrap(), 240);
        // config=13 (Hybrid 20ms), code=2 (2 frames) -> 1920
        assert_eq!(opus_packet_samples_48k(&[(13 << 3) | 2]).unwrap(), 1920);
        // config=19 (CELT 20ms), code=3, M=3 -> 2880 (60 ms)
        assert_eq!(opus_packet_samples_48k(&[(19 << 3) | 3, 3]).unwrap(), 2880);
        // empty packet -> error
        assert!(opus_packet_samples_48k(&[]).is_err());
        // code=3 missing count byte -> error
        assert!(opus_packet_samples_48k(&[(19 << 3) | 3]).is_err());
        // code=3 M=0 -> error
        assert!(opus_packet_samples_48k(&[(19 << 3) | 3, 0]).is_err());
    }

    #[test]
    fn ogg_packet_reader_validates_real_ffmpeg_opus_crc_and_toc() {
        if crate::binpath::ffmpeg_command()
            .arg("-version")
            .output()
            .map(|o| !o.status.success())
            .unwrap_or(true)
        {
            return;
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let opus_path = dir.path().join("real_51.opus");
        let st = crate::binpath::ffmpeg_command()
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=f=440:r=48000:d=1.2",
                "-ac",
                "6",
                "-c:a",
                "libopus",
                "-b:a",
                "256k",
                "-frame_duration",
                "20",
                "-mapping_family",
                "1",
                "-f",
                "opus",
            ])
            .arg(&opus_path)
            .status()
            .expect("ffmpeg opus");
        assert!(st.success());

        let file = File::open(&opus_path).expect("open opus");
        let mut r = OggPacketReader::new(BufReader::new(file));
        let head = r.next_packet().unwrap().expect("OpusHead");
        assert_eq!(parse_opus_head_pre_skip(&head).unwrap(), 312);
        let tags = r.next_packet().unwrap().expect("OpusTags");
        assert!(tags.starts_with(b"OpusTags"));

        let mut audio_pkts = 0u64;
        while let Some(pkt) = r.next_packet().expect("valid CRC page") {
            assert_eq!(opus_packet_samples_48k(&pkt).unwrap(), 960);
            audio_pkts += 1;
        }
        // ceil((57600 + 312) / 960) = 61 packets
        assert_eq!(audio_pkts, 61);
    }
}
