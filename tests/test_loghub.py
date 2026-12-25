"""LogHub sources: all four must parse, and injected lines must look native."""

import re

import pytest

from loghub_parser import LogHubFactory, LogHubSampler
from models import LogAction, LogSource
from server.log_anomaly_environment import LogAnomalyEnvironment

SOURCES = ["HDFS", "BGL", "OpenStack", "Apache"]

# First lines of the public LogHub 2k files, shortened
LOGHUB_LINES = {
    "HDFS": "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 terminating",
    "BGL": "APPREAD 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 "
    "R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected",
    "OpenStack": "nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO "
    "nova.osapi_compute.wsgi.server [req-38101a0b - - -] status: 200",
    "Apache": "[Sun Dec 04 04:47:44 2005] [notice] workerEnv.init() ok /etc/workers2.properties",
}


@pytest.mark.parametrize("source", SOURCES)
def test_real_format_round_trips(source):
    parser = LogHubFactory.get_parser(source)
    line = parser.parse_line(LOGHUB_LINES[source])
    assert line.component != "unknown"
    again = parser.parse_line(parser.render(line))
    assert (again.timestamp, again.component) == (line.timestamp, line.component)


def test_bgl_alert_label_is_hidden():
    line = LogHubFactory.get_parser("BGL").parse_line(LOGHUB_LINES["BGL"])
    assert line.raw_line.startswith("- ")


def test_long_file_is_sampled_at_a_seeded_position(tmp_path, monkeypatch):
    """Episodes shorter than the file always used its first lines."""
    (tmp_path / "hdfs_sample.log").write_text(
        "".join(f"081109 20{i // 60:02d}{i % 60:02d} 1 INFO dfs.X: {i}\n" for i in range(900))
    )
    monkeypatch.setattr("loghub_parser.DATA_DIR", str(tmp_path))
    sampler = LogHubSampler()
    starts = set()
    for seed in range(5):
        lines, _ = sampler.sample(LogSource.HDFS, 500, seed)
        numbers = [int(line.message) for line in lines]
        assert numbers == list(range(numbers[0], numbers[0] + 500))
        assert sampler.sample(LogSource.HDFS, 500, seed)[0] == lines
        starts.add(numbers[0])
    assert len(starts) > 1


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_every_source_plays(source, difficulty):
    env = LogAnomalyEnvironment()
    try:
        for seed in range(6):
            env.reset(difficulty=difficulty, seed=seed, data_source="loghub", log_source=source)
            truth = env.episode.ground_truth
            assert truth["data_source"] == "loghub"
            assert truth["log_source"] == source
            shape = {
                "HDFS": r"\d{6} \d{6} \d+ ",
                "BGL": r"- \d+ ",
                "OpenStack": r"\d{4}-\d\d-\d\d[T ]|nova-",
                "Apache": r"\[|\d+\.\d+\.",
            }[source]
            assert all(re.match(shape, line.raw_line) for line in env.episode.log_lines)
        result = env.step(
            LogAction(
                action_type="submit",
                anomaly_type=truth["anomaly_type"],
                component=truth["component"],
                start_time=truth["start_time"],
                end_time=truth["end_time"],
            )
        )
        assert result.reward == 1.0
    finally:
        env.close()
