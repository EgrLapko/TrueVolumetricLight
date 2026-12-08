#pragma once

// How much of the CPU the add-on's event handlers take (the game calls them for every draw, from all the threads that
// record its frame): each handler is wrapped (TIMED below) and its time added up per part, and the time waited for the
// lists' lock is counted too. Read once a second for Details.
// Only while Details is open (set_wanted): otherwise a wrapped handler costs one load of a flag. The sums are per
// thread (no counter shared between the game's threads), in the processor's time stamp counter, less what reading it
// takes (measured at start).

#include <atomic>
#include <cstdint>
#include <mutex>
#include <intrin.h>

namespace cpu_timing
{
	enum part : int { light_part, capture_part, main_part, tracking_part, descriptor_part, part_count };

	extern std::atomic<bool> s_on;

	// One thread's sums (only that thread adds to them; read once a second)
	struct alignas(64) thread_sums
	{
		std::atomic<uint64_t> ticks[part_count] = {}, calls[part_count] = {};
		std::atomic<uint64_t> lock_wait_ticks { 0 }, lock_waits { 0 };
	};
	thread_sums &this_thread();

	inline uint64_t now() { return __rdtsc(); }

	inline void add(std::atomic<uint64_t> &sum, uint64_t value)
	{
		sum.store(sum.load(std::memory_order_relaxed) + value, std::memory_order_relaxed);
	}

	struct scope
	{
		explicit scope(part which) : which(which), start(s_on.load(std::memory_order_relaxed) ? now() : 0) {}
		~scope()
		{
			if (start == 0)
				return;
			thread_sums &sums = this_thread();
			add(sums.ticks[which], now() - start);
			add(sums.calls[which], 1);
		}
		part which;
		uint64_t start;
	};

	template <part P, auto F>
	struct timed;
	template <part P, typename R, typename... A, R (*F)(A...)>
	struct timed<P, F>
	{
		static R call(A... args)
		{
			scope s(P);
			return F(args...);
		}
	};

	// A mutex that counts the time spent waiting for it
	class counted_mutex
	{
	public:
		void lock()
		{
			if (m.try_lock())
				return;
			if (!s_on.load(std::memory_order_relaxed))
			{
				m.lock();
				return;
			}
			const uint64_t start = now();
			m.lock();
			thread_sums &sums = this_thread();
			add(sums.lock_wait_ticks, now() - start);
			add(sums.lock_waits, 1);
		}
		bool try_lock() { return m.try_lock(); }
		void unlock() { m.unlock(); }

	private:
		std::mutex m;
	};

	// Details is open (called as it is drawn): measured for the next two seconds
	void set_wanted();

	// A present: once a second the sums become the last second's per-frame figures (frame_ms: per part, ms per frame)
	void on_present();
	struct report
	{
		double part_ms[part_count] = {};
		double calls_per_frame = 0.0;
		double lock_wait_ms = 0.0;
		uint64_t lock_waits = 0;
		bool valid = false;
	};
	report last_second();
}

#define TIMED(which, function) (&cpu_timing::timed<cpu_timing::which, function>::call)
