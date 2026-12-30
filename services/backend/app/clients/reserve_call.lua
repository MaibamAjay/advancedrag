-- Checks every limit on language model calls and records one call, in one step, so parallel
-- calls cannot slip past. Shared by the API, the worker and the evaluator:
-- services/backend/app/clients/ and services/evaluator/evaluator/ hold the same file (tested).
--
-- KEYS: 1 the application's calls of the last minute, 2 its calls today (a counter),
--       3 one user's calls of the last hour, 4 that user's tokens today (a counter);
--       3 and 4 are left out for calls that belong to no user
-- ARGV: 1 now, 2 call id, 3 tokens, 4 seconds until the daily quota resets,
--       5-7 application: calls/minute, tokens/minute, calls/day
--       8-10 user: calls/minute, tokens/minute, calls/hour
-- Calls are sorted sets: "<call id>:<tokens>" -> time.
-- Returns {"", 0}, or the limit that takes longest to clear and the seconds until it does.
local now, tokens = tonumber(ARGV[1]), tonumber(ARGV[3])
local reason, wait = '', 0

local function blocked(name, seconds)
  if seconds > wait then reason, wait = name, seconds end
end

local function check_minute(who, calls, max_calls, max_tokens)
  local minute, used = {}, 0
  for i = 1, #calls, 2 do
    local at = tonumber(calls[i + 1])
    if at > now - 60 then
      local spent = tonumber(string.match(calls[i], ':(%d+)$'))
      minute[#minute + 1] = {at = at, tokens = spent}
      used = used + spent
    end
  end
  if #minute >= max_calls then
    blocked(who .. '_minute', minute[#minute - max_calls + 1].at + 60 - now)
  end
  if used + tokens > max_tokens then
    local left, free_at = used, now + 60
    for _, call in ipairs(minute) do
      left, free_at = left - call.tokens, call.at + 60
      if left + tokens <= max_tokens then break end
    end
    blocked(who .. '_tokens', free_at - now)
  end
end

local function calls_since(key, seconds)
  redis.call('ZREMRANGEBYSCORE', key, '-inf', now - seconds)
  return redis.call('ZRANGE', key, 0, -1, 'WITHSCORES')
end

check_minute('app', calls_since(KEYS[1], 60), tonumber(ARGV[5]), tonumber(ARGV[6]))
if tonumber(redis.call('GET', KEYS[2]) or '0') >= tonumber(ARGV[7]) then
  blocked('app_day', tonumber(ARGV[4]))
end
if KEYS[3] then
  local calls, max_hour = calls_since(KEYS[3], 3600), tonumber(ARGV[10])
  check_minute('user', calls, tonumber(ARGV[8]), tonumber(ARGV[9]))
  local n = #calls / 2
  if n >= max_hour then
    blocked('user_hour', tonumber(calls[2 * (n - max_hour + 1)]) + 3600 - now)
  end
end
if reason ~= '' then return {reason, math.ceil(wait)} end

local call = ARGV[2] .. ':' .. ARGV[3]
redis.call('ZADD', KEYS[1], ARGV[1], call)
redis.call('EXPIRE', KEYS[1], 60)
redis.call('INCR', KEYS[2])
redis.call('EXPIRE', KEYS[2], 172800)
if KEYS[3] then
  redis.call('ZADD', KEYS[3], ARGV[1], call)
  redis.call('EXPIRE', KEYS[3], 3600)
  redis.call('INCRBY', KEYS[4], ARGV[3])
  redis.call('EXPIRE', KEYS[4], 172800)
end
return {'', 0}
