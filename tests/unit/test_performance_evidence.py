"""Offline checks for profiler inputs and calibration accounting."""

import csv
import json
import sqlite3
import sys
from contextlib import closing

import pytest

from gyaradax.performance import calibrate
from gyaradax.performance.evidence import read_ncu, read_nsys
from gyaradax.performance.model import Device


def test_ncu_raw_launches(tmp_path):
    path = tmp_path / "profile.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        stream.write("==PROF== Disconnected\n")
        writer = csv.writer(stream)
        writer.writerow(
            [
                "ID",
                "Kernel Name",
                "gpu__time_duration.sum",
                "dram__bytes_read.sum",
                "dram__bytes_write.sum",
                "lts__t_sectors.sum",
                "launch__registers_per_thread",
                "sm__warps_active.avg.pct_of_peak_sustained_active",
                *[
                    f"smsp__sass_thread_inst_executed_op_d{op}_pred_on.sum"
                    for op in ("add", "mul", "fma")
                ],
            ]
        )
        writer.writerow(
            [
                "",
                "",
                "µs",
                "Kbyte",
                "byte",
                "sector",
                "register/thread",
                "%",
                "inst",
                "inst",
                "Kinst",
            ]
        )
        name = "void stencil<1, 2>()"
        writer.writerow([0, name, 1.5, 2.5, "1,024", 8, 63, 12.5, 1, 3, 0.1])
        writer.writerow([1, name, "nan", 0, "n/a", 0, "", "", 1, 3, "-"])
    first, second = read_ncu(path)
    assert first["name"] == second["name"] == name
    assert first["source"] == "ncu" and first["timing_source"] == "ncu_replay"
    assert first["path"] == str(path) and first["line"] == 4
    assert first["duration_ns"] == 1500
    assert first["dram_bytes"] == 3524
    assert first["l2_bytes"] == 256
    assert first["fp64_flops"] == 204
    assert first["registers"] == 63
    assert first["occupancy"] == 0.125
    assert second["l2_bytes"] == 0
    assert second["metrics"]["dram__bytes_write.sum"]["value"] == "n/a"
    for key in ("duration_ns", "dram_bytes", "fp64_flops", "registers", "occupancy"):
        assert second[key] is None
    json.dumps([first, second], allow_nan=False)


def test_ncu_repeated_headers_and_total_precedence(tmp_path):
    path = tmp_path / "report.csv"
    path.write_text(
        "ID,Kernel Name,gpu__time_duration.sum,dram__bytes.sum,dram__sectors.sum\n"
        ",,ms,Mbyte,sector\n"
        "0,foo,0.125,1.5,5\n"
        "ID,Kernel Name,gpu__time_duration.sum,lts__t_bytes.sum,dram__sectors.sum\n"
        ",,ns,byte/s,sector\n"
        "0,bar,32,8,7\n"
    )
    first, second = read_ncu(path)
    assert first["duration_ns"] == 125000 and first["dram_bytes"] == 1500000
    assert second["duration_ns"] == 32 and second["dram_bytes"] == 224
    assert second["l2_bytes"] is None


def test_nsys_activities(tmp_path):
    path = tmp_path / "profile #1.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO StringIds VALUES (1,'short'), (2,'void launch(int)');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER,
                correlationId INTEGER, registersPerThread INTEGER, streamId INTEGER
            );
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (100, 102, 1, 42, 8, 32, 1),
                (5, 111, 1, 2, 7, 64, 2),
                (123, NULL, 42, NULL, 9, NULL, 1);
        """)
    first, second, last = read_nsys(path)
    assert first["source"] == "nsys" and first["timing_source"] == "nsys_activity"
    assert first["name"] == "void launch(int)" and first["duration_ns"] == 106
    assert first["correlation_id"] == 7 and first["registers"] == 64
    assert second["name"] == "short" and second["duration_ns"] == 2
    assert last["name"] is None and last["duration_ns"] is None
    json.dumps([first, second, last], allow_nan=False)


def test_nsys_inline_names_and_invalid_exports(tmp_path):
    path = tmp_path / "report.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        read_nsys(path)
    assert not path.exists()
    with closing(sqlite3.connect(path)) as db:
        with pytest.raises(ValueError, match="activity table"):
            read_nsys(path)
        db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL(start, end, name);
            INSERT INTO CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL VALUES (1, 0, 'test');
        """)
    (launch,) = read_nsys(path)
    assert launch["name"] == "test" and launch["duration_ns"] is None
    csv_path = tmp_path / "details.csv"
    csv_path.write_text("ID,Kernel Name,Metric Name,Metric Value\n")
    with pytest.raises(ValueError, match="--page raw"):
        read_ncu(csv_path)


def test_calibration_cli(tmp_path, monkeypatch):
    output = tmp_path / "device.json"
    data = {
        "name": "fixture",
        "sm": 90,
        "shared_sm": 233472,
        "shared_block": 232448,
        "reserved": 1024,
        "fp64_flops": 24_000_000_000,
        "copy_bytes": 600_000_000,
        "fma_ms": [1, 0.5, 10],
        "copy_ms": [0.1, 0.2, 3],
    }
    monkeypatch.setattr(sys, "argv", ["calibrate", "--output", str(output)])
    monkeypatch.setattr(calibrate, "_compile", lambda directory: directory / "fixture")
    monkeypatch.setattr(calibrate.subprocess, "check_output", lambda args: json.dumps(data))
    calibrate.main()
    device = Device.from_dict(json.loads(output.read_text()))
    assert device.fp64_tflops == 24
    assert device.hbm_gbs == 3000
