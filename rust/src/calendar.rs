//! Exact Gregorian civil date arithmetic in Unix epoch days (`Arrow Date32`).
//!
//! Uses Howard Hinnant's O(1) civil calendar algorithms (exact for all proleptic
//! Gregorian dates from 1900 through 2100+).

/// Convert `(year, month, day)` to days since `1970-01-01` (`Date32`).
#[inline]
pub fn ymd_to_days(year: i32, month: u32, day: u32) -> i32 {
    let y = year - i32::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u32; // [0, 399]
    let m_adj = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * m_adj + 2) / 5 + day - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe as i32 - 719_468
}

/// Convert days since `1970-01-01` (`Date32`) back to `(year, month, day)`.
#[inline]
pub fn days_to_ymd(days: i32) -> (i32, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i32 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + i32::from(m <= 2);
    (year, m, d)
}

/// Parse an ISO-8601 `"YYYY-MM-DD"` string to Unix epoch days (`Date32`).
pub fn parse_iso_date(s: &str) -> Result<i32, String> {
    let bytes = s.as_bytes();
    if bytes.len() != 10
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || !bytes[0..4].iter().all(u8::is_ascii_digit)
        || !bytes[5..7].iter().all(u8::is_ascii_digit)
        || !bytes[8..10].iter().all(u8::is_ascii_digit)
    {
        return Err(format!("invalid ISO date '{s}'; expected YYYY-MM-DD"));
    }
    let year: i32 = s[0..4]
        .parse()
        .map_err(|_| format!("invalid year in ISO date '{s}'"))?;
    let month: u32 = s[5..7]
        .parse()
        .map_err(|_| format!("invalid month in ISO date '{s}'"))?;
    let day: u32 = s[8..10]
        .parse()
        .map_err(|_| format!("invalid day in ISO date '{s}'"))?;
    if !(1900..=2100).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(format!("out-of-range calendar date '{s}' (expected year 1900..=2100)"));
    }
    let days = ymd_to_days(year, month, day);
    if days_to_ymd(days) != (year, month, day) {
        return Err(format!("non-existent calendar date '{s}'"));
    }
    Ok(days)
}

/// Convert epoch day + seconds within day to UTC-naive microseconds (`TimestampMicrosecond`).
#[inline]
pub fn days_to_timestamp_us(days: i32, seconds_of_day: i64) -> i64 {
    (i64::from(days) * 86_400 + seconds_of_day) * 1_000_000
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_and_leap_year_roundtrips() {
        assert_eq!(parse_iso_date("1970-01-01").unwrap(), 0);
        assert_eq!(days_to_ymd(0), (1970, 1, 1));
        assert_eq!(parse_iso_date("1969-12-31").unwrap(), -1);
        assert_eq!(days_to_ymd(-1), (1969, 12, 31));
        for d in ["1925-03-15", "2000-02-29", "2016-01-01", "2024-12-31", "2020-02-29"] {
            let v = parse_iso_date(d).unwrap();
            let (y, m, day) = days_to_ymd(v);
            assert_eq!(format!("{y:04}-{m:02}-{day:02}"), d);
        }
        assert!(parse_iso_date("2023-02-29").is_err());
    }
}
