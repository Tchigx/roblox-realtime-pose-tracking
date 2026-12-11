--!strict
-- PoseRetarget
-- Drives an R15 rig's limbs from MediaPipe landmarks.
--
-- Every limb is the same two-bone problem: a root, a mid and a tip landmark
-- driving two joints (AnimationConstraint / Motor6D). Only the indices, the
-- joints and the hinge direction differ, so they live in a table and share one
-- solver.
--
-- Capture is mirrored, so MediaPipe's right-side indices correspond to the
-- user's physical LEFT side. Same-named mapping is what produces the mirror.

local HttpService = game:GetService("HttpService")
local RunService = game:GetService("RunService")

local RELAY_URL = "http://localhost:8080/pose"
local POLL_INTERVAL = 0.12
local SMOOTHING = 0.35

local L_SHOULDER, R_SHOULDER = 11, 12
local L_ELBOW, R_ELBOW = 13, 14
local L_WRIST, R_WRIST = 15, 16
local L_HIP, R_HIP = 23, 24
local L_KNEE, R_KNEE = 25, 26
local L_ANKLE, R_ANKLE = 27, 28

local rig = workspace:WaitForChild("Rig")
local root = rig:WaitForChild("HumanoidRootPart") :: BasePart
root.Anchored = true

-- Starting frame for any limb: bone down local -Y, lateral axis along +X,
-- facing forward (-Z). `hinge` (+1 elbows, -1 knees) converts the measured
-- cross-product normal into this forward-facing +X axis instead of flipping
-- the limb frame 180 degrees backwards.
local REST_FRAME = CFrame.identity

type Joint = AnimationConstraint | Motor6D

local function motor(partName: string, motorName: string): Joint
	return rig:WaitForChild(partName):WaitForChild(motorName) :: Joint
end

-- hinge: which way the joint bends, as a sign on the body's lateral axis.
-- Elbows bend forward (+1). Knees bend backward (-1). This follows the joint,
-- not the side of the body -- both elbows are +1, both knees are -1.
type Chain = {
	name: string,
	rootIdx: number,
	midIdx: number,
	tipIdx: number,
	upper: Joint,
	lower: Joint,
	hinge: number,
	currentUpper: CFrame,
	currentLower: CFrame,
	targetUpper: CFrame,
	targetLower: CFrame,
	lastFrame: CFrame,
}

local CHAINS: { Chain } = {
	{
		name = "right arm",
		rootIdx = R_SHOULDER, midIdx = R_ELBOW, tipIdx = R_WRIST,
		upper = motor("RightUpperArm", "RightShoulder"),
		lower = motor("RightLowerArm", "RightElbow"),
		hinge = 1,
		currentUpper = CFrame.identity, currentLower = CFrame.identity,
		targetUpper = CFrame.identity, targetLower = CFrame.identity,
		lastFrame = REST_FRAME,
	},
	{
		name = "left arm",
		rootIdx = L_SHOULDER, midIdx = L_ELBOW, tipIdx = L_WRIST,
		upper = motor("LeftUpperArm", "LeftShoulder"),
		lower = motor("LeftLowerArm", "LeftElbow"),
		hinge = 1,
		currentUpper = CFrame.identity, currentLower = CFrame.identity,
		targetUpper = CFrame.identity, targetLower = CFrame.identity,
		lastFrame = REST_FRAME,
	},
	{
		name = "right leg",
		rootIdx = R_HIP, midIdx = R_KNEE, tipIdx = R_ANKLE,
		upper = motor("RightUpperLeg", "RightHip"),
		lower = motor("RightLowerLeg", "RightKnee"),
		hinge = -1,
		currentUpper = CFrame.identity, currentLower = CFrame.identity,
		targetUpper = CFrame.identity, targetLower = CFrame.identity,
		lastFrame = REST_FRAME,
	},
	{
		name = "left leg",
		rootIdx = L_HIP, midIdx = L_KNEE, tipIdx = L_ANKLE,
		upper = motor("LeftUpperLeg", "LeftHip"),
		lower = motor("LeftLowerLeg", "LeftKnee"),
		hinge = -1,
		currentUpper = CFrame.identity, currentLower = CFrame.identity,
		targetUpper = CFrame.identity, targetLower = CFrame.identity,
		lastFrame = REST_FRAME,
	},
}

-- Every landmark any chain needs, plus the four that define the body frame.
local NEEDED = { L_SHOULDER, R_SHOULDER, L_HIP, R_HIP }
for _, c in CHAINS do
	table.insert(NEEDED, c.rootIdx)
	table.insert(NEEDED, c.midIdx)
	table.insert(NEEDED, c.tipIdx)
end

-- R15 rest pose: every limb bone hangs straight down in its parent's space.
local BONE_REST = Vector3.new(0, -1, 0)

-- Below BEND_LOW the two bones are near parallel and their cross product is
-- noise; above BEND_HIGH it is trustworthy. Blend between.
local BEND_LOW, BEND_HIGH = 0.25, 0.50

-- Skip a chain when MediaPipe is not confident it can see the landmarks. An
-- unseen limb gets a plausible guess rather than nothing, so without this the
-- rig confidently animates a limb the camera never saw.
local MIN_VISIBILITY = 0.35

-- Fraction of the accumulated roll error bled off per update while a limb is
-- too straight to measure its plane. Carrying a frame forward gives
-- continuity, but with no way to forget, one bad frame during a tracking
-- glitch sticks permanently. This is the recovery path.
local ROLL_DECAY = 0.08

local function rotationBetween(a: Vector3, b: Vector3): CFrame
	if a.Magnitude < 1e-4 or b.Magnitude < 1e-4 then
		return CFrame.identity
	end
	local u, v = a.Unit, b.Unit
	local dot = math.clamp(u:Dot(v), -1, 1)
	if dot > 0.9999 then
		return CFrame.identity
	end
	if dot < -0.9999 then
		local axis = u:Cross(Vector3.new(1, 0, 0))
		if axis.Magnitude < 1e-4 then
			axis = u:Cross(Vector3.new(0, 0, 1))
		end
		return CFrame.fromAxisAngle(axis.Unit, math.pi)
	end
	return CFrame.fromAxisAngle(u:Cross(v).Unit, math.acos(dot))
end

-- Transform is applied in the joint's frame (after C0) while these rotations
-- are computed in Part0's space. Conjugating converts between them.
local function toJointSpace(m: Joint, rot: CFrame): CFrame
	local c0 = (m :: any).C0.Rotation
	return c0:Inverse() * rot * c0
end

-- Roll `frame` about its bone axis, toward `targetAxis`, by `amount` of the
-- way there. Both axes are projected perpendicular to the bone first, so this
-- only ever changes twist, never where the bone points.
local function rollToward(frame: CFrame, boneDir: Vector3, targetAxis: Vector3, amount: number): CFrame
	local current = frame.RightVector
	local target = targetAxis
	if target:Dot(current) < 0 then
		target = -target
	end

	local a = current - boneDir * current:Dot(boneDir)
	local b = target - boneDir * target:Dot(boneDir)
	if a.Magnitude < 1e-4 or b.Magnitude < 1e-4 then
		return frame
	end
	a, b = a.Unit, b.Unit

	local angle = math.atan2(a:Cross(b):Dot(boneDir), math.clamp(a:Dot(b), -1, 1))
	return CFrame.fromAxisAngle(boneDir, angle * amount) * frame
end

-- Orientation of the upper bone.
--
-- Remembering just a hinge AXIS was not enough: stored in body space, it
-- eventually lines up with the rotating bone, the perpendicular projection
-- collapses, and the limb snaps half a turn. So carry the whole FRAME and
-- parallel-transport it -- rotate last frame's orientation by the smallest
-- rotation taking its bone direction onto the current one. Roll rides along
-- continuously with no degenerate configuration.
--
-- Then correct the roll. When the limb is bent, aim at the measured limb
-- plane, as far as the bend justifies. When it is too straight to measure,
-- bleed slowly back toward the neutral hinge axis so a bad frame inherited
-- from a tracking glitch cannot persist indefinitely.
local function solveUpper(
	upperDir: Vector3,
	lowerDir: Vector3,
	lastFrame: CFrame,
	hinge: number
): CFrame
	-- The bone runs along local -Y, so its direction is the negated up vector.
	local prevBone = -lastFrame.UpVector
	local frame = rotationBetween(prevBone, upperDir) * lastFrame

	local raw = upperDir:Cross(lowerDir)
	local bend = raw.Magnitude

	if bend < BEND_LOW then
		return rollToward(frame, upperDir, Vector3.new(1, 0, 0), ROLL_DECAY)
	end

	local t = math.clamp((bend - BEND_LOW) / (BEND_HIGH - BEND_LOW), 0, 1)
	return rollToward(frame, upperDir, raw.Unit * hinge, t)
end

local function bodyFrame(p: { [number]: Vector3 }): CFrame?
	if not (p[L_SHOULDER] and p[R_SHOULDER] and p[L_HIP] and p[R_HIP]) then
		return nil
	end

	local shoulderMid = (p[L_SHOULDER] + p[R_SHOULDER]) / 2
	local hipMid = (p[L_HIP] + p[R_HIP]) / 2

	local up = shoulderMid - hipMid
	local across = p[R_SHOULDER] - p[L_SHOULDER]
	if up.Magnitude < 1e-3 or across.Magnitude < 1e-3 then
		return nil
	end

	up = up.Unit
	local forward = across.Unit:Cross(up)
	if forward.Magnitude < 1e-3 then
		return nil
	end
	forward = forward.Unit

	return CFrame.fromMatrix(shoulderMid, up:Cross(forward).Unit, up, -forward)
end

local function toVec(lm: { number }): Vector3
	return Vector3.new(lm[1], -lm[2], lm[3])
end

-- Visibility is the 4th value in each landmark: how confident the model is
-- that it actually saw this point rather than inferred it.
local function visible(lm: { number }?): boolean
	return lm ~= nil and (lm[4] == nil or lm[4] >= MIN_VISIBILITY)
end

local lastTimestamp = 0

task.spawn(function()
	while true do
		local ok, res = pcall(function()
			return HttpService:RequestAsync({
				Url = RELAY_URL .. "?since=" .. tostring(lastTimestamp),
				Method = "GET",
			})
		end)

		if ok and res.Success then
			local decodeOk, decoded = pcall(HttpService.JSONDecode, HttpService, res.Body)
			local batch = if decodeOk and type(decoded) == "table" and type(decoded.frames) == "table"
				then decoded.frames
				else nil
			if batch and #batch > 0 then
				local newest = batch[#batch]
				lastTimestamp = newest.t
				local lms = newest.landmarks

				local p: { [number]: Vector3 } = {}
				for _, i in NEEDED do
					local lm = lms[i + 1]
					if visible(lm) then
						p[i] = toVec(lm)
					end
				end

				local body = bodyFrame(p)
				if body then
					for _, c in CHAINS do
						local a, b, d = p[c.rootIdx], p[c.midIdx], p[c.tipIdx]
						if a and b and d then
							local upperVec = b - a
							local lowerVec = d - b
							if upperVec.Magnitude < 1e-4 or lowerVec.Magnitude < 1e-4 then
								-- Coincident landmarks produce a zero vector whose .Unit is NaN,
								-- which would poison Transform permanently via Lerp.
								c.lastFrame = REST_FRAME
								continue
							end
							local upperDir = body:VectorToObjectSpace(upperVec).Unit
							local lowerDir = body:VectorToObjectSpace(lowerVec).Unit

							local upperRot = solveUpper(upperDir, lowerDir, c.lastFrame, c.hinge)
							c.lastFrame = upperRot
							local lowerLocal = upperRot:VectorToObjectSpace(lowerDir)

							c.targetUpper = toJointSpace(c.upper, upperRot)
							c.targetLower = toJointSpace(c.lower, rotationBetween(BONE_REST, lowerLocal))
						else
							-- Tracking lost for this limb. Hold the last pose,
							-- but drop the carried frame so re-acquisition
							-- starts clean instead of inheriting whatever
							-- state the glitch left behind.
							c.lastFrame = REST_FRAME
						end
					end
				end
			end
		elseif not ok then
			warn("[Pose]", res)
			task.wait(1)
		end

		task.wait(POLL_INTERVAL)
	end
end)

RunService.PreSimulation:Connect(function()
	for _, c in CHAINS do
		c.currentUpper = c.currentUpper:Lerp(c.targetUpper, SMOOTHING)
		c.currentLower = c.currentLower:Lerp(c.targetLower, SMOOTHING)
		c.upper.Transform = c.currentUpper
		c.lower.Transform = c.currentLower
	end
end)

print("[Pose] retargeting " .. #CHAINS .. " limb chains")
