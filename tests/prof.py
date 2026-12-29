"""Profile selected tests. args: out.prof pytest args"""
import cProfile, sys, pstats, pytest
p = cProfile.Profile(); p.enable(); rc = pytest.main(sys.argv[2:]); p.disable(); p.dump_stats(sys.argv[1])
for k in ("tottime", "cumtime"): pstats.Stats(p).sort_stats(k).print_stats(32)
sys.exit(rc)
