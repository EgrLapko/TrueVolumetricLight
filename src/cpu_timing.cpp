#include "cpu_timing.hpp"
#include <windows.h>
#include <vector>

namespace cpu_timing
{
	std::atomic<bool> s_on { false };

	namespace
	{
		std::mutex s_threads_mutex;
		std::vector<thread_sums *> s_threads; // (never freed: the game keeps its threads)
		std::atomic<uint64_t> s_wanted_until { 0 };
		uint64_t s_frames = 0;
		uint64_t s_window_qpc = 0, s_window_tsc = 0;
		uint64_t s_overhead = 0; // ticks a scope counts with nothing inside it
		thread_sums s_previous;  // all threads' sums at the window's start
		std::mutex s_report_mutex;
		report s_report;

		void total(thread_sums &out)
		{
			for (int i = 0; i < part_count; ++i)
			{
				out.ticks[i].store(0);
				out.calls[i].store(0);
			}
			out.lock_wait_ticks.store(0);
			out.lock_waits.store(0);
			std::lock_guard<std::mutex> lock(s_threads_mutex);
			for (const thread_sums *t : s_threads)
			{
				for (int i = 0; i < part_count; ++i)
				{
					add(out.ticks[i], t->ticks[i].load(std::memory_order_relaxed));
					add(out.calls[i], t->calls[i].load(std::memory_order_relaxed));
				}
				add(out.lock_wait_ticks, t->lock_wait_ticks.load(std::memory_order_relaxed));
				add(out.lock_waits, t->lock_waits.load(std::memory_order_relaxed));
			}
		}

		uint64_t qpc()
		{
			LARGE_INTEGER t;
			QueryPerformanceCounter(&t);
			return static_cast<uint64_t>(t.QuadPart);
		}
	}

	thread_sums &this_thread()
	{
		thread_local thread_sums *sums = nullptr;
		if (sums == nullptr)
		{
			sums = new thread_sums();
			std::lock_guard<std::mutex> lock(s_threads_mutex);
			s_threads.push_back(sums);
		}
		return *sums;
	}

	void set_wanted()
	{
		s_wanted_until = GetTickCount64() + 2000;
	}

	void on_present()
	{
		const bool wanted = GetTickCount64() < s_wanted_until.load();
		if (!wanted)
		{
			s_on = false;
			return;
		}
		if (!s_on.load())
		{
			if (s_overhead == 0)
			{
				uint64_t least = ~0ull;
				for (int i = 0; i < 1000; ++i)
				{
					const uint64_t a = now(), b = now();
					least = b - a < least ? b - a : least;
				}
				s_overhead = least != 0 ? least : 1;
			}
			total(s_previous);
			s_frames = 0;
			s_window_qpc = qpc();
			s_window_tsc = now();
			s_on = true;
			std::lock_guard<std::mutex> lock(s_report_mutex);
			s_report.valid = false;
			return;
		}
		s_frames++;
		LARGE_INTEGER f;
		QueryPerformanceFrequency(&f);
		const uint64_t t = qpc();
		if (t - s_window_qpc < static_cast<uint64_t>(f.QuadPart))
			return;
		// (the time stamp counter's rate, from this second)
		const double ms_per_tick = static_cast<double>(t - s_window_qpc) * 1000.0 / static_cast<double>(f.QuadPart) /
			static_cast<double>(now() - s_window_tsc);
		thread_sums sums;
		total(sums);
		const double frames = static_cast<double>(s_frames);
		report r;
		uint64_t all_calls = 0;
		for (int i = 0; i < part_count; ++i)
		{
			const uint64_t calls = sums.calls[i].load() - s_previous.calls[i].load();
			const uint64_t ticks = sums.ticks[i].load() - s_previous.ticks[i].load();
			const uint64_t overhead = calls * s_overhead;
			r.part_ms[i] = static_cast<double>(ticks > overhead ? ticks - overhead : 0) * ms_per_tick / frames;
			all_calls += calls;
		}
		r.calls_per_frame = static_cast<double>(all_calls) / frames;
		r.lock_wait_ms = static_cast<double>(sums.lock_wait_ticks.load() - s_previous.lock_wait_ticks.load()) * ms_per_tick / frames;
		r.lock_waits = (sums.lock_waits.load() - s_previous.lock_waits.load()) / s_frames;
		r.valid = true;
		for (int i = 0; i < part_count; ++i)
		{
			s_previous.ticks[i].store(sums.ticks[i].load());
			s_previous.calls[i].store(sums.calls[i].load());
		}
		s_previous.lock_wait_ticks.store(sums.lock_wait_ticks.load());
		s_previous.lock_waits.store(sums.lock_waits.load());
		s_frames = 0;
		s_window_qpc = t;
		s_window_tsc = now();
		std::lock_guard<std::mutex> lock(s_report_mutex);
		s_report = r;
	}

	report last_second()
	{
		std::lock_guard<std::mutex> lock(s_report_mutex);
		return s_report;
	}
}
